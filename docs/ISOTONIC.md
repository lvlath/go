<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (C) 2025-2026 katalvlaran -->
# Isotonic binary calibration

Import `github.com/lvlath/go/ml/isotonic`. Fit a nondecreasing probability map from finite scalar scores, known binary outcomes and positive integer multiplicities. The package uses only the Go standard library. It does not train features, infer orientation, accept arbitrary real weights, smooth or clip probabilities, infer timestamps, select decision thresholds or update models online.

## When to choose the package

Use an existing frozen score whose larger values should correspond to higher event risk. Its scale need not be [0,1]: a margin, logit, anomaly score or an existing probability is admissible. A single-class calibration sample and a constant fitted map are valid outcomes, not evidence of predictive value. Use [Logistic](LOGISTIC.md) or [GBDT](GBDT.md) to train a classifier and [ForecastScore](FORECASTSCORE.md) to compare paired binary predictions on a later common cohort. None of these packages is an isotonic import dependency.

## Mathematics and exact pooling

Sort the K distinct scores. For every equal-score group, aggregate positive weight P and total weight T. Minimize

$$
\min_{0\le q_1\le\cdots\le q_K\le1}\sum_i w_i(q_{g(i)}-y_i)^2.
$$

![Weighted objective](https://latex.codecogs.com/svg.image?%5Cmin_%7Bq_1%5Cle%5Ccdots%5Cle%20q_K%7D%5Csum_i%20w_i(q_%7Bg(i)%7D-y_i)%5E2)

Here g maps each source row to its unique score, w is Count and y is Label. At a block the objective is T*q²-2*P*q+P, with derivative 2*T*q-2*P. Its unconstrained minimizer P/T lies in [0,1]. All T are positive, so the knot objective is strictly convex and the fitted knot values are unique. The pool-adjacent-violators algorithm (PAVA) combines adjacent groups whose means violate nondecreasing order; it repeats until the tail satisfies the constraint. Merging equal means also preserves the optimum and produces the unique maximal constant intervals. The standard weighted PAVA optimality result applies to this quadratic objective, not to arbitrary nonconvex losses or the continuation between knots.

Compare exact fractions using

$$
P_L T_R \ge P_R T_L.
$$

Each operand is at most 2^53 and every product is at most 2^106. `bits.Mul64` returns both uint64 words of the exact product; compare high words before low words. For k=2^40 the increasing fractions k/(2k+1) and (k+1)/(2k+3) differ by 1/((2k+1)(2k+3)), but their binary64 quotients coincide. They must remain separate. In the reverse order they pool; exactly equal fractions always pool.

```text
admit context, rows and byte budget -> accumulate exact totals
  -> stable merge sort of original row indices
  -> group equal scores -> push one knot -> pool nonincreasing tail
  -> verify bounds, strict exact order and conserved counters
  -> copy exactly B blocks -> final cancellation check -> publish
```

Both signs of zero form one knot and published zero endpoints are positive zero. Other finite binary64 scores, including subnormals, retain their values. Input rows are never reordered or modified. Each knot is pushed once, and every merge removes one stack entry. After sorting, grouping and pooling take O(n) logical work.

## API and result ownership

| API | Meaning |
| --- | --- |
| `Fit(ctx, rows)` | Canonical fit; produces an immutable `*FitResult` or nil with an error. |
| `(*FitResult).Blocks()` | Detached slice of maximal plateaus in score order. |
| `(*FitResult).Predict(score, mode, boundary)` | Canonical prediction with explicit interpolation and boundary policies. |
| `(*FitResult).PredictStepLeft(score, boundary)` | Delegates to Predict with StepLeft, preserving diagnostics and errors. |
| `(*FitResult).PredictLinear(score, boundary)` | Delegates to Predict with Linear, preserving diagnostics and errors. |
| `(*FitResult).IsNil()`, `(*PredictionResult).IsNil()` | Pointer identity only, including typed nil. |

`Observation.Score` is the ordering coordinate, `Label` is 0 or 1, and `Count` is positive integer multiplicity (use 1 for a single outcome). Never count correlated copies of an outcome as independent evidence.

`Block.Low` and `High` are inclusive endpoints; `Positives` and `Total` retain exact numerator and denominator; `Rows` counts source records; `Knots` counts distinct scores in the block. In a published fit, 1<=Knots<=Rows<=Total<=2^53 and 0<=Positives<=Total. The block intervals are disjoint and ordered, with strictly increasing exact frequencies. Summation across blocks recovers the admitted row, knot, total and positive counts.

Fit borrows rows read-only until return. Do not mutate them concurrently. A successful model owns an exactly B-element backing slice, not the n-capacity working stack. `Blocks` copies scalar records; each `PredictionResult` is detached. Concurrent read methods are safe without locks. Replacing a shared model pointer remains the caller's responsibility. A nonnil zero `FitResult` is uninitialized, even though IsNil returns false. A zero probability is valid, not missingness.

## Prediction laws

| Query location | StepLeft | Linear | Provenance |
| --- | --- | --- | --- |
| Inclusive [Low,High] | P/T | P/T | Same block twice, Outside=false |
| Strict gap | Left P/T | Exact linear continuation | Left and right indices, Outside=false |
| Outside, Reject | ErrOutOfRange | ErrOutOfRange | Nil result |
| Outside, Clamp | Nearest endpoint frequency | Nearest endpoint frequency | Same endpoint block twice, Outside=true |

Both policy enumerations must be explicit; zero and unknown values are invalid. Plateau endpoints belong to the plateau, including unobserved coordinates inside pooled intervals. A strict gap uses adjacent endpoints H (left High) and L (right Low), never plateau centers. Binary search finds the first High >= score after checking the fitted domain.

For Linear in a strict gap:

$$
q=q_L+(q_R-q_L)\frac{s-H}{L-H}.
$$

![Exact linear continuation](https://latex.codecogs.com/svg.image?q%3Dq_L%2B%28q_R-q_L%29%5Cfrac%7Bs-H%7D%7BL-H%7D)

Use exact `big.Rat.SetFloat64` coordinates and unsigned `big.Int.SetUint64` count operands passed to `Rat.SetFrac`. No signed narrowing, floating endpoint subtraction, intermediate quotient rounding or probability clipping occurs. `Rat.Float64` rounds once. For H=-MaxFloat64, L=MaxFloat64 and s=0, t is exactly 1/2 even though the floating width would overflow. Every finite binary64 coordinate is a multiple of 2^-1074 with scaled magnitude below 2^2098. A positive gap width in these units is below 2^2099; multiplying by the two count denominators adds at most 106 bits. This bounds the rational problem independently of training size (big-number GCD and arithmetic still cost more than scalar division). On a plateau the two integers are exactly representable as binary64 and one division gives the rounded probability without a rational allocation.

The two indices in `PredictionResult` refer to the same fitted sequence returned by Blocks. In a gap StepLeft also reports both neighbors, even though its probability comes from the left. Outside is a domain diagnostic, not statistical confidence. Clamp never extends a slope beyond the fit.

## Complete usage

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/ml/isotonic"
)

func main() {
    rows := []isotonic.Observation{
        {Score: 2, Label: 1, Count: 2},
        {Score: 1, Label: 0, Count: 2},
        {Score: 2, Label: 0, Count: 1},
        {Score: 3, Label: 0, Count: 1},
        {Score: 4, Label: 1, Count: 1},
    }
    model, err := isotonic.Fit(context.Background(), rows)
    if err != nil { log.Fatal(err) }
    blocks, err := model.Blocks()
    if err != nil { log.Fatal(err) }
    for _, block := range blocks {
        fmt.Printf("%.0f..%.0f: %d/%d\n", block.Low, block.High, block.Positives, block.Total)
    }
    prediction, err := model.PredictLinear(3.5, isotonic.Reject)
    if err != nil { log.Fatal(err) }
    fmt.Println(prediction.Probability, prediction.LowerBlock, prediction.UpperBlock, prediction.Outside)
}
```

Expected output:

```text
1..1: 0/2
2..3: 2/4
4..4: 1/1
0.75 1 2 false
```

## Admission, errors and resources

Fit admits context (nil, then canceled), nonempty shape, row and byte budgets before allocating. It checks each original row in the following order: finite Score, binary Label, individual Count, remaining aggregate weight. The first invalid row determines the error and its zero-based index is wrapped with `%w`. Check errors with `errors.Is`, not diagnostic text.

| Error | Meaning |
| --- | --- |
| ErrNilContext | Missing Fit context |
| context.Canceled / context.DeadlineExceeded | Context failure during admission or processing |
| ErrEmpty | No rows |
| ErrResource | More than 1,000,000 rows, unrepresentable payload or total count above 2^53 |
| ErrNaNInf | Nonfinite score |
| ErrLabel | Label outside {0,1} |
| ErrWeight | Count outside [1,2^53] |
| ErrInvariant | Inconsistent internal ordering, bounds, stack or sufficient statistics |
| ErrNilResult | Nil or zero-value fit accessed |
| ErrPolicy | Unknown or zero interpolation/boundary enumeration |
| ErrOutOfRange | Finite query outside the fitted interval under Reject |

Prediction precedence is receiver, policies, finite score, then boundary. Every public failure returns nil, not a partially populated result. Fit polls at phase boundaries and at most every 1,024 logical positions or merges and checks again before publication; this is not a hard wall-clock latency guarantee. Runtime OOM is not recoverable.

| Stage | Time | Payload |
| --- | --- | --- |
| Admission | O(n) | O(1) |
| Stable order | O(n log n) | Two n-element native int arrays |
| Group/pool | O(n) | At most n blocks |
| Verify/publish | O(B) | Compact B-element copy |
| Blocks | O(B) | O(B) detached copy |
| Predict | O(log B) | O(1) relative to B; bounded wide rational scratch for a Linear gap |

The worst-case fit payload is bounded before allocation by n*(2*nativeIntBytes+2*48), at most 112,000,000 bytes on 64-bit, 104,000,000 on 32-bit (conservative block bound). This excludes borrowed input and allocator/runtime overhead. Retained fit payload is O(B) and does not depend on the discarded working stack.

## Four chronological cohorts and evidence

```text
W1: mature primary training -> freeze primary score producer
W2: later mature additional-classifier training -> freeze its output
W3: later mature calibration labels + frozen scalar scores -> Fit
W4: untouched test -> freeze predicted probabilities before outcome maturity
                      -> evaluate common admitted episode IDs
```

The application owns issue/label availability, target and horizon, score orientation, exclusions, model identity and decision policy. Use [WalkForward](WALKFORWARD.md) where the chronological evidence calls for it. For an already-frozen classifier W1/W2 may have occurred externally, but W3 must still be disjoint from training and W4. Select continuation and range policy before test outcomes. Compare raw probabilities, an existing frozen policy, training-only frequency and calibrated probabilities on the identical admitted IDs. Report all scheduled queries, Outside (by side and total), rejection and unknown outcomes separately. With Reject, disclose coverage loss and compare the same supported cohort; do not delete inconvenient observations silently.

`forecastscore.ScoreBinary` compares paired Brier, Gain, reliability bins and ECE, not strict log loss. Use its Included mask for the caller-side log-loss calculation. For y=1 the strict contribution is -log(p); for y=0 it is -log1p(-p). Contradicted zero or one has +Inf loss; correctly predicted endpoints have zero loss. Do not add epsilon to hide infinite loss. Weighted Brier for compressed known independent outcomes is sum Count*(p-y)^2 / sum Count; the unweighted forecastscore rows represent individual episodes, so do not pass each compressed record as though it had unit multiplicity.

## Operational examples and verification

The five [executable scenarios](../ml/isotonic/example_test.go) use engineered cohorts, not proprietary or live historical observations. Each demonstrates a complete fit, query and consumption decision or diagnostic.

| Scenario | Operational question | Verified witness |
| --- | --- | --- |
| Repeated scores | Which bearing alarms should receive inspection? | 600 outcomes; neighboring 40 and 55 levels pool into 30/200. |
| Reversed health score | Is a score-ranked rollout meaningful? | 600 outcomes collapse to 126/600; no ranked rollout. |
| Gap policy | How does a payment-review threshold react to intermediate scores? | At score 400, StepLeft=0.06, Linear=0.12. |
| Domain shift | Does an SLO workload surge exceed calibration support? | 5/12 queries outside; Reject withholds five; Clamp flags five. |
| Rare-event holdout | Does calibration improve a later shipment dispatch forecast? | 30/1,200 events; five plateaus; 400 clamped outcomes. |

In the last scenario Brier is 0.024378 for the frozen frequency, 0.027283 for raw and 0.024217 for calibrated probabilities. Strict log loss in nats is respectively 0.116961, 0.136709 and 0.113889. The fixture illustrates the audit procedure, not generalization, causality or a deployment guarantee. A contradictory zero-probability stress event yields infinite loss. Investigate the high outside share even if Brier improves.

```sh
go test ./ml/isotonic -count=1 -coverprofile=isotonic.cover
go tool cover -func=isotonic.cover
go test ./ml/isotonic -run '^Example' -count=1 -v
go test -race ./ml/isotonic -count=1
go vet ./ml/isotonic
go test ./ml/isotonic -run '^$' -bench BenchmarkStages -benchmem -benchtime=1x
```

The external suite checks an independent exact partition oracle through ten unique knots, including mixed-label groups, permutation/weight scaling, split multiplicity, near-equal fractions, extreme endpoints, bit-level rational rounding, sentinel precedence, cancellation, compact storage and concurrent reads. A test-build-only bridge permits invariant and stage checks without exporting production internals. The admission target is at least 92% of statement weights for the package and each executable file. Benchmark 1,024/65,536/1,000,000 records with equal, increasing, alternating and decreasing exact frequencies; report K and B independently of n and distinguish plateau versus gap prediction cost. A single timing observation is not a throughput guarantee.

See [Tutorial](TUTORIAL.md#isotonic-foundations), [FAQ](FAQ_%26_TIPS.md#isotonic-faq) and [UES](lvlath_UES.md).
