<!--
  File: docs/GBDT.md
  Package reference: github.com/lvlath/go/ml/gbdt
  Purpose: Deterministic binary logistic histogram boosting, its numerical law,
           resource admission, public API, independent verification and causal use.
  Contract status: Implemented Go API; no serialized model format or deployment claim.
  Scope: Finite tabular binary targets, shallow greedy second-order trees.
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
-->

# GBDT - deterministic histogram binary logistic boosting

**Import:** `github.com/lvlath/go/ml/gbdt` · **Family:** [ML](../ml/README.md) · **Contract:** [doc.go](../ml/gbdt/doc.go) · **API:** [api.go](../ml/gbdt/api.go) · **Examples:** [example_test.go](../ml/gbdt/example_test.go)

## Contents

1. [Purpose and boundaries](#purpose)
2. [Public API and ownership](#api)
3. [Mathematics and golden witness](#mathematics)
4. [Training kernel and determinism](#kernel)
5. [Resource admission and cancellation](#resources)
6. [Runnable usage and scenarios](#usage)
7. [Chronological comparison and consumer integration](#composition)
8. [Verification and performance](#verification)
9. [Failure modes and limitations](#pitfalls)

<a id="purpose"></a>

## 1. Purpose and boundaries

`gbdt` fits a finite additive model of shallow binary trees for one observed Bernoulli target. Each tree uses a second-order approximation of logistic loss at the preceding ensemble margin. Candidate thresholds are observed training quantiles rather than all real numbers or all possible exact splits. The algorithm is greedy: it accepts only strictly improving splits that satisfy the child row-count floor.

Use it as a nonlinear competitor to an affine probability model such as [logistic](LOGISTIC.md). For example, an apparently cheap quote may have insufficient replenishment under a combination of relative request size, spread and snapshot age. Fit one event definition and use frozen predictions to test whether those interactions have predictive value. A successful fit establishes neither calibrated held-out probabilities nor executable orders.

| Need | Owner |
| --- | --- |
| Binary logistic second-order shallow trees | `ml/gbdt` |
| Binary affine logit, slope regularization and explicit prior | `ml/logistic` |
| Causal feature availability and label maturity | Caller adapter with `timeseries/asof` and `evaluation/walkforward` |
| Paired Brier, reliability and evaluation masks | `evaluation/forecastscore` |
| Actual fills, balances, risk and execution decisions | Consumer's reconciled data and policy |

There is no multiclass mode, missing-value inference, stochastic sampling, early stopping, calibration, GPU, parallel split search, SHAP, sample weighting or model serialization. There is no external training framework, scaler, graph or matrix dependency. The only imports of the mathematical package are from the Go standard library. `Plan` is explicit; no omitted field selects a different solver.

<a id="api"></a>

## 2. Public API and ownership

### 2.1 Canonical operations and honest wrappers

| Signature | Meaning |
| --- | --- |
| `Fit(ctx, d, p) (*FitResult, error)` | Canonical complete training boundary. |
| `FitRows(ctx, x, y, cols, p) (*FitResult, error)` | Sets `Rows=len(y)` in a borrowed Data descriptor; delegates to Fit. |
| `Predict(ctx, model, x, rows) (*PredictionResult, error)` | Canonical full-ensemble prediction boundary. |
| `model.Predict(ctx, x, rows) (*PredictionResult, error)` | Same batch operation through a value handle. |
| `model.PredictRow(ctx, row) (*PredictionResult, error)` | Predict with rows=1; both output slices have length one on success. |
| `model.PredictProbability(ctx, row) (float64, error)` | Projects a single probability; zero with an error is not a forecast. |
| `model.FeatureCount() int` | Frozen feature width; zero for zero Model. |
| `model.RoundCount() int` | Actual completed tree count; zero for zero Model. |
| `model.NodeCount(round) (int, bool)` | Actual populated node count, not capacity; `(0,false)` if absent. |
| `model.Node(round, preorder) (Cut, bool)` | Detached scalar snapshot in root-left-right order; `(Cut{},false)` if absent. |

Metadata access is O(1), no allocation and no error channel. Invalid or negative indices never dereference state. Metadata can be queried on a zero Model; prediction cannot. The Model handle is a value with unexported immutable state. There is no constructor for arbitrary nodes. Copying the handle shares read-only state; it does not clone the ensemble.

### 2.2 Input and plan

`Data.Rows=n` and `Data.Cols=d` are positive. `X` is a flat row-major slice of exactly `n*d` finite float64 cells; `Y` has exactly `n` uint8 values, each 0 or 1, and both classes must occur. Index `(i,j)` is `X[i*d+j]`. The caller owns units, feature order, target identity and source availability. A deliberate missing-feature encoding requires a previously specified finite substitute plus an explicit mask feature if needed. An unknown outcome is never class zero.

| Plan field | Valid domain | Operational role |
| --- | --- | --- |
| `Rounds` | positive int | Exactly T trees; all rounds run even for leaf-only trees. |
| `Depth` | 1..4 | Maximum number of root-to-leaf edges; at most 31 nodes per tree. |
| `Bins` | 2..256 | Requested quantile grid; actual buckets can be fewer. |
| `MinLeaf` | 1..n | Minimum rows in each child, not a curvature threshold. |
| `LearnRate` | finite, (0,1] | Shrinkage applied once to each selected leaf during replay. |
| `Lambda` | finite, strictly positive | L2 penalty on an unshrunk leaf, in summed derivative units. |
| `MinGain` | finite, nonnegative | Strict comparison: only gain > MinGain is admitted. |
| `MaxCells` | positive int | Limits fit and future prediction feature cells. |
| `MaxNodes` | positive int | Admits all worst-case requested tree nodes before fitting. |

A zero Plan is invalid. Negative zero is numerically zero, so it is accepted for MinGain but not for Lambda or LearnRate. No parameter is reduced in response to a budget or an unsuccessful split.

### 2.3 Result invariants

`FitResult.Model` is immutable after success. `Loss` contains T+1 unpenalized mean natural-log losses: index 0 describes the class-frequency intercept, and index k+1 the first k+1 trees. `TreeNodes[k]` is the populated node count in zero-based round k, not its reservation. A complete constant tree counts as one. `PredictionResult.Margin` is the accumulated real-valued logit, and `Probability` is its rounded sigmoid. Both prediction slices are independently owned, even for empty batches.

`Fit` and `Predict` return nil on any error, never partial diagnostics or forecasts. Both result pointers implement `IsNil() bool`; the method tests pointer identity only, including a typed nil in an interface. A caller-created `&FitResult{}` is not nil, but its Model is not fitted. A successful empty prediction has two non-nil empty slices, whereas a zero Model yields ErrModel.

Input buffers are borrowed read-only until the operation returns. After Fit the model contains only tree arrays, feature count, base margin, learning rate and MaxCells. Training pairs, quantile arrays, bin codes, labels, derivatives and scratch do not escape. Mutating X, Y, Loss, TreeNodes or a returned Cut after success cannot affect a copied Model's predictions. Shallow copies of public result structs still alias their own public slice backing arrays; independent predictions do not alias one another. Concurrent reads through shared Model values are safe; concurrent mutation of a borrowed input or reassignment of the same caller-owned handle is not supported.

### 2.4 Node schema

| Cut field | Internal node | Leaf |
| --- | --- | --- |
| Feature | zero-based column | -1 |
| Threshold | finite observed train value, zero canonicalized | +0 |
| Gain | finite, strictly above MinGain | +0 |
| Rows | training population reaching the node | training population reaching leaf |
| Leaf | false | true |
| Weight | +0 | finite, unshrunk Newton weight |

Indices are preorder, not breadth-first. Left child follows its parent; private right-child index skips the entire left subtree. Node copies expose no private offset or mutable tree. Use NodeCount with Node for inspection; never infer actual tree size from Depth or TreeNodes supplied by an untrusted caller.

<a id="mathematics"></a>

## 3. Mathematics and golden witness

### 3.1 Logistic functional and stable derivatives

Let y_i be an admitted binary label, z_i a raw margin and n_1,n_0 the positive and negative counts. At the intercept-only stage,

$$
z_i^{(0)}=\log(n_1/n_0),\qquad \sigma(z)=\frac{1}{1+\exp(-z)}.
$$

For both numerical tails evaluate e=exp(-abs(z)) and den=1+e. At nonnegative z, use `(1/den,e/den)` for `(sigma(z),sigma(-z))`; swap the tails at negative z. This avoids exponent overflow and never subtracts a rounded probability from one. With positive labels use the negative tail directly:

$$
g_i=\begin{cases}\sigma(z_i),&y_i=0,\\-\sigma(-z_i),&y_i=1,\end{cases}\qquad h_i=\sigma(z_i)\sigma(-z_i).
$$

At z=40,y=1, g is about -4.2483542553e-18 and h is about +4.2483542553e-18 although sigma(z) rounds to one. Using `p-1` and `p*(1-p)` would lose both derivatives. At sufficiently extreme margins the small tail can naturally underflow; the contract does not invent a floor or clip.

All derivatives are frozen for one round before any tree node is grown. For a node with original rows I and fixed current margins, define the second-order approximation with one candidate constant leaf weight w:

$$
G=\sum_{i\in I}g_i,\quad H=\sum_{i\in I}h_i,\qquad q(w)=Gw+\tfrac12(H+\lambda)w^2.
$$

Since Lambda is positive, the real-arithmetic quadratic is strictly convex. Solving q'(w)=0 gives

$$
w^*=-\frac{G}{H+\lambda},\qquad q(w^*)=-\frac{G^2}{2(H+\lambda)}.
$$

### 3.2 Split gain and stopping

For the candidate partition into L and R, the reduction relative to one parent leaf is

$$
\operatorname{gain}=\tfrac12\left(\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right).
$$

Use the represented binary64 scores, not an exact-arithmetic ranking or epsilon equivalence relation. The implementation squares G, adds Lambda to H and divides, then evaluates the stated child/parent expression. A nonfinite evaluated parent score, candidate gain, weight or updated margin fails with ErrNumeric. Exclude candidates whose children each do not reach MinLeaf before their gain is evaluated. Stop at the requested depth, insufficient rows for two children, or absence of a strict winner. No pruning or post-fit model selection follows. MinGain is an admission floor; it is not part of the reported leaf weight or loss.

If round k routes observation i to leaf j, the canonical update is

$$
z_i^{(k+1)}=z_i^{(k)}+\eta w_{k,j}.
$$

Use exactly this traversal and update in training and prediction. The reported unpenalized loss is

$$
L_k=\frac{1}{n}\sum_{i=1}^n\operatorname{softplus}((1-2y_i)z_i^{(k)}),\qquad
\operatorname{softplus}(v)=\max(v,0)+\log1p(\exp(-|v|)).
$$

The implementation sums stable softplus terms with Neumaier compensation in source order and divides once by n. If the compensated total is nonfinite, the operation fails even if a different scaled algorithm might produce a finite mean. The trace excludes Lambda and may increase after a full Newton update. A lower training loss does not imply improved held-out Brier, calibration or net returns.

### 3.3 Observed quantile ranks

For column j, sort detached `(value,originalRow)` pairs by value then increasing source index. Convert either sign of zero to positive zero in this buffer only. For b=1..B-1 select the one-based rank

$$
r_b=\left\lceil\frac{bn}{B}\right\rceil=b\left\lfloor\frac{n}{B}\right\rfloor+\left\lfloor\frac{b(n\bmod B)+B-1}{B}\right\rfloor.
$$

No product b*n is formed: the first term is at most n, and the remainder numerator is at most 255*255+255=65280. Drop repeated ranks' values and the maximum. There are at most min(B,n)-1 thresholds; a constant column has no split. A bucket code is the number of thresholds strictly less than x. Equality is always left. `uint8` is sufficient: B<=256, so the last valid code is 255. The monotone encoding cursor is already uint8 and only increments while its int value is smaller than the number of thresholds; it cannot increment from 255.

### 3.4 Neumaier reduction and ordering

For each added binary64 scalar a, let t=s+a. Add `(s-t)+a` to compensation c when abs(s)>=abs(a), otherwise `(a-t)+s`; assign s=t. Publish s+c. This preserves more low-order information than a naive sum, but is not exact rational arithmetic. Use separate compensated gradient and Hessian accumulators. Counts remain exact integers.

1. Accumulate the parent independently in ascending original row order.
2. For each ascending feature, add row derivatives to its bins in that same source order.
3. Accumulate rounded bin totals into right suffixes in descending bin order, independently of the parent and left.
4. Accumulate the left prefix in ascending bin order. Compare only finite gain strictly above the current best, initialized to MinGain.

The first exact tie wins by construction: ascending feature, then ascending observed threshold. Do not introduce a tolerance, subtract left sums from parent sums, interchange compensated reduction orders or parallelize the split scan. In floating-point arithmetic those changes can alter the winning structure.

### 3.5 Golden four-row witness

With X=[0,1,2,3], Y=[0,0,1,1], Depth=1, Bins=2, Rounds=1, Lambda=1, LearnRate=1, MinLeaf=2 and MinGain=0, the initial logit is zero. The sole quantile rank is 2, so threshold=1. Parent G=0, H=1; left G=1, H=0.5; right G=-1,H=0.5. Both child weights have magnitude 2/3; gain=2/3. The tree is

```text
           0: feature 0 <= 1
           ┌──────┴──────┐
           ▼             ▼
     1: w=-2/3      2: w=+2/3
         rows=2         rows=2
```

At x=1 the probability is about 0.339243631234, and at Nextafter(1,+Inf) it is about 0.660756368766. The trace starts at ln(2) and ends at log1p(exp(-2/3)). See `TestGolden`, `TestNextafter` and `TestMinGainRepresentableBoundary`: an immediately lower represented MinGain admits the split, equality and an immediately larger value refuse it.

Symmetric XOR with both labels equally represented on either side of every first cut has zero first gain. It remains a leaf under this strict policy, even with larger Depth. Repeated columns with exactly equal gain choose the lower index. An unbalanced constant sample remains leaf-only; its initial class-frequency probability and entropy are checked independently in `TestUnbalancedConstantPrior`.

<a id="kernel"></a>

## 4. Training kernel and determinism

```text
Finite train X,Y + explicit Plan + context
                  │
                  ▼
     validate shape, budgets, values, labels
                  │
                  ▼
     detached column sorts → observed cuts → uint8 codes
                  │
                  ▼
     base margin and initial loss
                  │
     ┌────────────▼─────────────────────────┐
     │ for every requested round           │
     │ freeze g,h from preceding margins   │
     │ independent parent → histogram      │
     │ independent suffix + prefix → gain │
     │ stable partition → left → right     │
     │ raw-threshold replay → next loss    │
     └────────────┬─────────────────────────┘
                  ▼
      final cancellation check → immutable ensemble
                  │                    │
                  ▼                    ▼
     Node / metadata queries    Predict on finite rows
```

`impl_bins.go` owns one reusable detached pair buffer and column-major codes, so histogram visits for a feature use contiguous code storage. `impl_tree.go` owns the derivative reductions, split choice and stable row partition. Two forward write cursors preserve left and right relative row order in one shared scratch buffer; both partitions are copied into the current rows slice before any child reuses scratch. A tree is built in preorder using a single reserved node array. `impl_boost.go` computes derivatives and loss, refreshes the original row order for each round and commits only to private state. `impl_predict.go` owns the single raw-threshold traversal used by both training replay and inference.

```text
fit(ctx,d,p):
  layout = validate all inputs and worst-case payload
  cuts,codes = prepare once on train
  margins = base log odds for every training row
  loss[0] = stable mean loss(margins,labels)
  for round in increasing order:
    g,h = derivatives(margins,labels)
    rows = original ascending source indices
    tree = grow(rows,depth=0), left subtree before right
    for each training row in original order:
      margins[row] = advance(margins[row],tree,raw X[row])
    loss[round+1] = stable mean loss(margins,labels)
  final context check
  publish complete model and detached diagnostics
```

No holdout enters `Fit` unless the caller incorrectly supplies it as training data. Predict cannot modify the trained model, nor can it improve its buckets using a new batch. Exact structural repeatability is governed by the fixed input, arithmetic, order and toolchain; no cross-architecture bitwise promise is made for all transcendental computations. The numerical oracle tolerance is not a production split-selection rule.

<a id="resources"></a>

## 5. Resource admission and cancellation

### 5.1 Ordered public errors

| Stage | Fit | Predict |
| --- | --- | --- |
| 1 | ErrNilContext for nil context interface | same |
| 2 | existing ctx.Err() | same |
| 3 | ErrPlan | ErrModel for zero Model |
| 4 | ErrShape: nonpositive dimensions, unrepresentable product, wrong lengths, MinLeaf>Rows | ErrShape: negative rows, unrepresentable product or wrong length |
| 5 | ErrBudget: cells, planned bucket grid, worst-case nodes, payload bytes | ErrBudget: frozen MaxCells or payload bytes |
| 6 | ErrValue: first nonfinite X, flat row-major order | ErrValue: every feature, including unused columns |
| 7 | ErrValue: first nonbinary label, then ErrClass if single class | not applicable |
| Work | cancellation or ErrNumeric, no partial artifact | cancellation or ErrNumeric, no partial artifact |

Classify with errors.Is, including wrapped round/node/feature-column diagnostics. Do not parse strings or log training values. A usable non-nil context is required; arbitrary unusable typed-nil implementations are outside the domain. Validation order is observable: shape-product overflow is ErrShape, byte/node overflow or caller-limit excess is ErrBudget, and a value error cannot bypass a preceding budget failure.

### 5.2 Memory bounds

Let K=min(B,n) and C=n*d. For each depth D the full tree reserves N=2^(D+1)-1 nodes; T*N must fit MaxNodes even on constant data. Check C<=MaxCells and the planned d*K grid, independently of the byte check. Depth is validated before shifting. Check products by division before multiplying, and subtract each admitted payload from the remaining aggregate capacity. T+1 fits after worst-case node admission. The conservative aggregate byte ceiling is min(MaxInt,2^40-1) on the supported 32/64-bit Go targets; it is not a memory-availability guarantee. Budget admission also includes borrowed input payload in this logical accounting.

| Payload | Conservative width/count |
| --- | --- |
| Input X, Y and column codes | 8*C + n + C bytes |
| Detached pair buffer | 16*n |
| Cut backing storage and column descriptors | 8*d*K + 24*d |
| Margins, g, h, original indices, scratch | (3*8+2*8)*n |
| Reusable histogram and independent suffix | (40+24)*K |
| Worst-case reserved nodes | 56*T*N |
| Tree slice descriptors and TreeNodes | (24+8)*T |
| Loss and model/result descriptors | 8*(T+1)+56+56 |

These are logical upper bounds, not allocator class sizes or runtime stack/GC overhead. Some storage is no longer needed by the time later arrays are allocated; the sum deliberately over-admits the resource charge rather than assuming prompt garbage collection. `Predict` checks its complete input and two float64 output slices (plus their descriptors). The fitted cell limit is not an overrideable inference option. Chunk an already valid feature schema into smaller batches if required. Never silently reduce Depth, Bins or Rounds to pass admission.

### 5.3 Work complexity

Sorting d detached columns takes O(d*n*log(n)); selecting requested ranks adds O(d*B). The total number of rows across the nodes at one depth is n at most. Building one histogram per feature at each active node costs O(d*m) for its m rows; processing its prefix/suffix costs O(d*K). Stable partition and per-round replay add O(n*D). There are O(2^D) nodes per tree. Therefore

$$
\operatorname{Time}=O(d(n\log n+B)+T(ndD+2^DdB)).
$$

The d*B preparation term is dominated by the admitted T>=1 and D>=1 tree bound, so this also gives O(d*n*log(n)+T*(n*d*D+2^D*d*B)). Space is O(nd+n+dB+T*2^D), including reserved node capacity, one pair buffer, one row-partition scratch and reused histogram/suffix. Recursion depth is at most four. Full prediction includes checking all d features of every row before tree traversal: O(1+rows*(d+T*D)) time and O(1+rows) output space. Traversal alone is O(rows*T*D); it is not the entire public API cost.

### 5.4 Cooperative context

Entry, preallocation, before/after each column sort, node boundaries, between rounds, long passes at logical indices 0,256,... and the final publication boundary are checked. Prediction also polls inside each long round replay for a single row. Sorting one column is the documented noninterruptible stage. Cancellation after the final successful publication check cannot retroactively revoke the artifact. No panic/recover-based OOM handling or hard real-time deadline is promised.

<a id="usage"></a>

## 6. Runnable usage and scenarios

The following complete program uses only Go and the public API. It fixes the golden witness and the exact boundary between two adjacent float64 values. Save it outside the package directory or execute an explicit file list from the module root.

```go
package main

import (
    "context"
    "fmt"
    "math"
    "os"

    "github.com/lvlath/go/ml/gbdt"
)

func run() error {
    ctx := context.Background()
    plan := gbdt.Plan{
        Rounds: 1, Depth: 1, Bins: 2, MinLeaf: 2,
        LearnRate: 1, Lambda: 1, MinGain: 0,
        MaxCells: 4, MaxNodes: 3,
    }
    result, err := gbdt.FitRows(ctx, []float64{0, 1, 2, 3}, []uint8{0, 0, 1, 1}, 1, plan)
    if err != nil { return err }
    model := result.Model
    cut, ok := model.Node(0, 0)
    count, present := model.NodeCount(0)
    if !ok || !present || count != 3 || cut.Leaf || cut.Threshold != 1 {
        return fmt.Errorf("unexpected golden structure")
    }
    q, err := model.Predict(ctx, []float64{1, math.Nextafter(1, math.Inf(1))}, 2)
    if err != nil { return err }
    fmt.Printf("feature=%d threshold=%.0f gain=%.6f nodes=%d\n", cut.Feature, cut.Threshold, cut.Gain, count)
    fmt.Printf("p(left/right)=%.6f/%.6f loss=%.6f->%.6f\n", q.Probability[0], q.Probability[1], result.Loss[0], result.Loss[1])
    return nil
}

func main() {
    if err := run(); err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
}
```

Expected output:

```text
feature=0 threshold=1 gain=0.666667 nodes=3
p(left/right)=0.339244/0.660756 loss=0.693147->0.414370
```

The five larger [executable examples](../ml/gbdt/example_test.go) use engineered, reproducible observations with stated units, separate fitted and forecast rows and caller-owned operational policies. They require no downloaded prices or auxiliary data files.

| Example | Training / holdout | Consumed result |
| --- | --- | --- |
| `ExampleFit_quoteQuality` | 18 / 4 snapshots | Quote age and spread, p-usable, bad admissions and needless refreshes. |
| `ExampleFit_executionAvailability` | 24 / 6 probes | GBDT, frozen training frequency and visible-volume rule; Brier on five known labels, observed quantities, missed, failed and unknown admissions. |
| `ExampleModel_Node_duplicateSensors` | 16 historical sensor rows | Exact lower-column tie, repeatable node audit and separate sensor-disagreement policy. |
| `ExamplePredict_shiftedScale` | 16 historical service rows | Extreme workload does not change nodes, losses or earlier prediction prefix; out-of-support review. |
| `ExampleFit_constantChannel` | 16 maintenance cycles | No split on a constant mode; new mode review remains necessary despite unchanged probability. |

In the execution example the event is at least 99 units observed from a 100-unit request over a fixed horizon. The training frequency is 13/24. The six test probes include one unknown outcome, not a failure. GBDT and the volume rule admit 4/6 and 3/6; their known admitted quantities are 299 and 142 units, respectively. Brier on the same five known labels is 0.012 (GBDT), 0.243 (train frequency), and 0.600 (binary volume rule). These are engineered demonstration results rounded for display, not historical performance estimates. Preserve the baseline's semantics and distinguish the binary decision rule scored as 0/1 from a calibrated probability.

<a id="composition"></a>

## 7. Chronological comparison and consumer integration

```text
source events + explicit availability
                 │
                 ▼
        walkforward.Split
          ┌──────┴────────┐
          ▼               ▼
  mature train rows    issuable later rows
       ┌──┴─────┐              │
       ▼        ▼              │
    logistic   gbdt           │
       └──┬─────┘              │
          ▼                    ▼
        frozen models → predictions recorded before outcomes
                               │
                         mature target join
                               ▼
                       forecastscore.ScoreBinary
```

These are caller-side artifact routes, not mandatory Go imports. `logistic` uses mean-loss slope L2 and may explicitly anchor a single class with a balanced prior; `gbdt` uses summed per-leaf Newton derivatives and requires both classes. Do not assume equal Lambda values or introduce an unrequested GBDT prior to make a single-class window pass. Count and report excluded windows. Align feature identities and target versions before any score. For logistic, preserve its frozen transform when one is required; GBDT does not need it. Refit preprocessing and observed bins independently in each training window. Do not train on calibration or final control unless the experiment explicitly restarts with a new model identity and new independent test.

### 7.1 Consumer boundary for an execution-availability experiment

The following describes the caller contract for a v23-style shadow research process, not an API dependency or bundled private application script.

| Stage | Required policy/evidence |
| --- | --- |
| `probes` | Scheduled ID, instrument and direction, requested amount, fixed 3-second horizon, source revision, availability of each feature, and observed outcome status. Use a fixed success threshold (for reproduction, at least 99 of 100 USDT), grid and latency assumptions. Never shorten the risk window after an early observed result. |
| `learn` | Fit one model per direction on matured, admissible rows only. Freeze feature order/units, target and budgets. Choose B, D, T, Lambda, shrinkage, leaf floor and decision cutoff only inside earlier chronological tuning windows. Keep calibrator fitting separate from model fitting and final evaluation. |
| `evaluate` | Record forecasts before their outcomes. On one shared original-index cohort compare fixed train frequency, visible-depth rule, logistic and GBDT with identical horizon and execution assumptions. Score probability Brier and reliability separately from policy decisions. |

For each policy report all scheduled opportunities, issue coverage, known score cohort, admissions and unknown admissions, known admitted observed quantity, failed admissions and rejected feasible opportunities. For m common matured labels, Brier is sum((p_i-y_i)^2)/m. Missing outcomes remain missing and require sensitivity analysis; removal must not silently change the population. Use calendar-block uncertainty and predeclared decisions when progressing beyond illustrative research. Profitability needs a different target and ledger; confirmation of a modeled visible-depth fill requires independent exchange evidence and adequate multi-level book information. No package probability places or authorizes an order.

<a id="verification"></a>

## 8. Verification and performance

All package tests use `package gbdt_test`, standard Go test facilities, typed literals and deterministic generators. The independent oracle enumerates direct partitions on observed cuts without production histograms and uses rational sums for balanced cases and reference derivative groups; a separate multi-round oracle recomputes expected derivatives, preorder topology, margins and every loss from its own state. Numeric checks use `1e-12+1e-11*abs(want)`; exact integer indices, thresholds and tie witnesses do not use that tolerance.

| Tier | Coverage of the finite domain |
| --- | --- |
| Routine `go test` and `go test -race` | Independent row multisets through 6x3, ordered binary matrices through 4x3, nonconstant binary labels, additional repeated/multi-valued fixtures, multi-round independent witness, guard/ownership/cancellation and boundary tests. |
| Explicit full ordered oracle | All ordered matrices over {0,1} with 2..6 rows and 1..3 columns, all nonconstant labels, for the oracle's fixed plan. 17,590,392 fits. Not an exhaustive test of all float64 values or hyperparameters. |

The second tier is opt-in to avoid paying for millions of fits on each CI or race invocation. Shards are independent and named; Go's test parallelism does not make the production tree search parallel. Run it explicitly for numerical or ordering changes. Per-file and package statement coverage must each reach the inclusive 92% threshold using weighted statements without rounding; a file with no instrumented statements is N/A. Coverage does not prove branch completeness.

```sh
gofmt -l ml/gbdt
go vet ./ml/gbdt
golangci-lint run ./ml/gbdt/...
go test ./ml/gbdt -count=1
go test -race ./ml/gbdt -count=1
go test ./ml/gbdt -count=1 -covermode=atomic -coverprofile=gbdt.coverage.out
go tool cover -func=gbdt.coverage.out
go test ./ml/gbdt -run '^TestExhaustiveOrderedBinaryOracle$' -count=1 -parallel=4 -timeout=10m -args -gbdt.exhaustive
go test ./ml/gbdt -run '^$' -fuzz '^FuzzAdmission$' -fuzztime=10s
go test ./ml/gbdt -run '^Example' -count=1 -v
go test ./ml/gbdt -run '^$' -bench '^BenchmarkGBDT$' -benchmem -count=3
```

The coverage profile is a generated Go tool artifact, not a required fixture. `go tool cover -func` is useful for inspection, but its displayed rounded function percentages are not an exact per-file gate. Sum the profile's NumStmt weights per source file, with each weight covered once if its execution count is positive, then compare covered*100 >= total*92. Generate a fresh profile from the actual checkout. The separate extended flag applies only to this package, not `go test ./...`.

The benchmark suite measures 1k×8, 10k×32 and 50k×48 with T=32, D=3, B=32 and 128, in three regimes: PreparePrefix (actual public admission/copy/sort/encoding prefix ending at a logical cancellation checkpoint, including context setup/teardown), complete Fit, and single-row Predict including full feature validation and output allocation. PreparePrefix is not a pure sorting benchmark and must not be represented as one. All fixture creation and prediction model fitting occurs before the measured loop. Use repeated comparable runs with Go version, SHA, CPU, architecture, GOMAXPROCS, ns/op, B/op and allocs/op; do not infer an acceleration from a single smoke measurement or test-suite scheduling.

<a id="pitfalls"></a>

## 9. Failure modes and limitations

- **Quantile leakage:** never calculate thresholds on a concatenation of train and holdout. A finite future extreme is routed by existing cuts only; it cannot modify model diagnostics. Correct chronological provenance still belongs to the consumer.
- **Approximate tie handling:** exact ties keep the lower feature then lower threshold. A one-ULP difference is a strict difference. A symmetric XOR can legitimately remain unresolved.
- **Saturated derivatives:** never derive g or h by subtraction from a probability rounded to one, or log loss from rounded endpoints. Natural binary64 underflow is distinct from artificial clipping.
- **Budget evasion:** even an all-constant feature set reserves the requested worst-case node count; do not shorten Rounds or Depth. Native-int representability does not imply available physical heap.
- **Out-of-distribution predictions:** a finite probability is not a confidence interval or guarantee of extrapolation. Detect unsupported workload ranges and novel constant-channel values in the caller.
- **Unknown targets and policies:** false outcome availability is not a binary zero. Keep probabilities, decision flags, simulated quantities and confirmed executions separate.
- **State ownership:** do not expose private tree slices or keep input buffers in a fitted model. Inspect read-only scalar copies, preserve schema metadata externally and check errors before using any output.

## References

- Tianqi Chen and Carlos Guestrin, *XGBoost: A Scalable Tree Boosting System* (2016), [arXiv:1603.02754](https://arxiv.org/abs/1603.02754). The second-order leaf and split formulation motivates the kernel; this package does not implement the complete XGBoost algorithm or its model format.
- Arnold Neumaier, *Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen*, ZAMM 54 (1974), 39–51. Compensated summation is used here in a fixed binary64 order.
- [Universal Engineering Standard](lvlath_UES.md), [tutorial](TUTORIAL.md#gbdt-foundations), [FAQ](FAQ_%26_TIPS.md#gbdt-faq), [composition maps](PACKAGE_COMPOSITION.md), [forecast scoring](FORECASTSCORE.md), [chronological admission](WALKFORWARD.md).
