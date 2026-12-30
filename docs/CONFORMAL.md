<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/CONFORMAL.md
  Package reference: github.com/lvlath/go/ml/conformal
  Purpose: teach exact split-conformal rank selection and outward interval calibration.
  Contract status: implemented API; package charter and source govern behavior.
  Scope: frozen regression forecasts, a separate mature calibration sample, finite
  closed bounds, exact fractional alpha, explicit abstention and caller-side evaluation.
  License: AGPL-3.0-only.
-->

# Conformal: conservative split-conformal calibration for regression

[Package charter](../ml/conformal/doc.go) · [API](../ml/conformal/api.go) ·
[Executable examples](../ml/conformal/example_test.go) ·
[Tutorial](TUTORIAL.md#conformal-foundations) · [FAQ](FAQ_%26_TIPS.md#conformal-faq)

## 1. Choose the mathematical operation

`conformal` answers how much to expand a frozen point or interval regression
forecast using a separate calibration cohort, and whether a finite order
statistic is attainable at a prescribed nominal error level. It does **not**
train a predictor, estimate the probability of a binary event, choose alpha,
certify a safety decision or authorize an order.

| Input/artifact | Owner | Contract |
| --- | --- | --- |
| Prepared training data, feature transforms, coefficients | `ols`, `ridge`, another regression rule, or the caller | Freeze every learned parameter before the calibration cohort. |
| Issue/label coordinates and maturity | `evaluation/walkforward` and caller adapter | Admit separate periods; preserve original identifiers, unavailable labels and maximum risk endpoints. |
| Paired base bounds and observed targets | Caller | Same frozen rule, units, target definition, horizon, episode identity. |
| Radius, rank, ties, immutable calibration | `conformal.Fit` | Exact rank and outward nonnegative scores; no model training. |
| New closed intervals | `conformal.Apply` | Detached output in original prediction order, or explicit absence. |
| Coverage, width, decisions, costs and risk | Caller | Compare the same eligible cohort and separately report selection, missingness and unknown outcomes. |

`isotonic` maps a frozen score to a binary probability using mature binary
labels; `conformal` expands regression intervals in target units. Neither is a
replacement for the other. `forecastscore` scores binary predictions;
`pairedloss` can compare paired point errors. Neither computes the conformal
interval coverage contract by merely receiving a regression radius.

```text
 Training rows ──────────────► frozen regression + transforms
                                           │
 Separate admitted calibration issues ────► frozen base forecasts
                                           │   mature calibration labels
                                           ▼           │
                                 conformal.Example ◄───┘
                                           │
                                 conformal.Fit + Plan
                                           │
                                 immutable Calibration
                                           │
 New base forecasts ───────────► conformal.Apply
                                           │
                                    issued intervals
                                           │   later eligible outcomes
                                           ▼           │
                                    coverage audit ◄───┘
```

All edges above are caller-owned artifact flow. The `conformal` package imports
only the Go standard library, not `core`, `matrix`, `ridge`, `walkforward` or an
evaluation package.

## 2. Score and exact finite-sample rank

Let each frozen forecast be a closed interval `[l_i,u_i]`, where both endpoints
and target `y_i` are finite binary64 values in one scale. Point forecasts use
`[p_i,p_i]`. Inverted intervals are rejected, not reordered.

$$
s_i=\max(0,\ l_i-y_i,\ y_i-u_i).
$$

![Nonnegative distance score](https://latex.codecogs.com/svg.image?s_i%3D%5Cmax%280%2Cl_i-y_i%2Cy_i-u_i%29)

The kernel compares the target with the lower endpoint, then the upper endpoint;
only the violated side is evaluated. Inside or on a boundary, the score is
exactly positive zero. This avoids overflow in an unnecessary opposite-sign
subtraction. It also prevents the shrinking intervals allowed by the original
signed CQR score `max(l-y,y-u)`. The chosen nonnegative score is a different,
conservative contract. For a point forecast it is the absolute error before
outward rounding.

Let `Alpha = Fraction{Num, Den}`, with `0 < Num < Den`, and let `n` be the
nonempty admitted calibration count. The rank is one-based:

$$
k=\left\lceil (n+1)\frac{\mathrm{Den}-\mathrm{Num}}{\mathrm{Den}}\right\rceil.
$$

![Exact ceiling rank](https://latex.codecogs.com/svg.image?k%3D%5Cleft%5Clceil%28n%2B1%29%5Cfrac%7B%5Cmathrm%7BDen%7D-%5Cmathrm%7BNum%7D%7D%7B%5Cmathrm%7BDen%7D%7D%5Cright%5Crceil)

The checked rank boundary uses integer arithmetic only:

```text
validate fraction, row limit, signed count
z = (uint64(n) + 1) * uint64(Den - Num)
d = uint64(Den)
k = z / d
if z % d != 0: k = k + 1
check k fits the signed destination; convert to int
```

`MaxRowsLimit = 2^31-2`. Thus `n+1 <= 2^31-1`, and `Den-Num <= 2^32-2`,
so `z <= (2^31-1)(2^32-2) < 2^63`. The rank is in `[1,n+1]`, so the
conversion to `int` is safe even for a 32-bit target. Explicit checks at the
conversion boundary preserve these facts without suppressing integer-overflow
analysis. Unreduced fractions, e.g. `4/10` and `2/5`, select the same rank.

A finite order statistic exists exactly when

$$
(n+1)\mathrm{Num}\ge\mathrm{Den},\qquad n_{\min}=\left\lceil\frac{\mathrm{Den}}{\mathrm{Num}}\right\rceil-1.
$$

This is a **rank feasibility** condition, not a recommendation for statistical
sample size. `Plan.Rank(n)` performs this preflight without allocating data or
checking hypothetical payload bytes. A plan can permit a count for preflight
that is too large for `Fit` on a particular architecture.

### 2.1. Three levels on one sample

Point forecast `0`, targets `[-2,0,1,-1]`. Private sorted scores: `[0,1,1,2]`.

| Alpha | Rank | Finite | Radius | Below | Equal | Applied to point 3 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 2/5 | 3 | true | 1 | 1 | 2 | [2,4] |
| 1/5 | 4 | true | 2 | 3 | 1 | [1,5] |
| 1/10 | 5 | false | +0 (inactive) | 4 | 0 | unavailable |

For a finite fit, the selected outward-rounded score is `scores[k-1]`;
`Below < Rank <= Below+Equal`. Ties are exact binary64 comparisons and are not
interpolated or arbitrarily broken. Different exact distances may round to the
same conservative score. The private score array is discarded after Fit.

At `k=n+1`, the formal infinite-radius construction has no finite equivalent.
Fit succeeds with a valid model, `Finite=false`, `Radius=+0`, `Below=n` and
`Equal=0`. Never substitute the maximum residual. For an actually finite zero
radius, `Finite=true` and the unchanged base interval is meaningful.

### 2.2. Why float64 rank is not an acceptable shortcut

For `n=2147483646`, `Num=2`, `Den=4294967295`, the exact rank is `2147483647`.
The common binary64 calculation `ceil(float64(n+1)*(1-float64(Num)/float64(Den)))`
returns `2147483646`. It would falsely claim an attainable interval. The
`TestRankNearLimit` and `TestRankFullUnsignedDomain` witnesses use independent
`big.Int` arithmetic and require no giant allocation.

## 3. Directed numerical arithmetic

A finite selected radius `r` expands a base forecast `[l,u]`:

$$
[L,U]=[\operatorname{roundDown}(l-r),\operatorname{roundUp}(u+r)].
$$

![Outward closed interval](https://latex.codecogs.com/svg.image?%5BL%2CU%5D%3D%5B%5Coperatorname%7BroundDown%7D%28l-r%29%2C%5Coperatorname%7BroundUp%7D%28u%2Br%29%5D)

Both scores and endpoints share one prescribed binary64 TwoSum transform under
round-to-nearest with gradual underflow. The explicit operation boundaries
prevent evaluation in extended precision across the transform:

```text
s = round(a + b)
z = round(s - a)
t = round(s - z)
u = round(a - t)
v = round(b - z)
e = round(u + v)
```

If every intermediate is finite, `a+b = s+e` exactly. An upper endpoint or
positive score needs `Nextafter(s,+Inf)` only when `e>0`; a lower endpoint needs
`Nextafter(s,-Inf)` only when `e<0`. Otherwise retain `s`. The result is the
closest representable outer endpoint, not an arbitrary extra ULP. Reject any
non-finite intermediate or directed result with `ErrNumeric`. Canonicalize
published signed zeros to positive zero; preserve nonzero subnormals.

| Case | Required behavior |
| --- | --- |
| Exact `1+1` | `2`, no extra ULP. |
| `1+2^-54` as an upper endpoint | `1+2^-52`; ordinary nearest rounding to `1` would be inward. |
| `1-2^-54` as a lower endpoint | `1-2^-53`; ordinary nearest rounding to `1` would be inward. |
| Smallest positive binary64 subnormal as a score | Preserve it; do not apply a universal epsilon. |
| `[-MaxFloat64,MaxFloat64]`, target `MaxFloat64` | Score `+0`; do not evaluate either irrelevant difference. |
| Required outward endpoint exceeds finite range | `ErrNumeric`, nil result, not abstention. |
| Finite ordinary sum but non-finite TwoSum intermediate | `ErrNumeric` under this deliberately strict arithmetic policy. |

A new summation algorithm with a wider intermediate domain is not a drop-in
optimization unless the numeric contract is explicitly revised. Tests compare
against exact `math/big.Rat.SetFloat64` operands; the rational reference is not
used in the production path. Unconditional `Nextafter` is wrong for exact
endpoints and can itself create a needless overflow at `MaxFloat64`.

## 4. Statistical guarantee and its limits

For a fixed fitted rule and exchangeable calibration and new scores, the rank
of the new score among the `n+1` scores is uniform after random tie-breaking.
With distinct scores, exactly `k` of the `n+1` possible held-out positions are
covered by the finite k-th calibration score. With ties and conservative
outward rounding, coverage can increase. On the domain where the scoring
transform and interval construction are defined and finite, a finite rank
provides the usual marginal lower bound

$$
\Pr\{Y_{\mathrm{new}}\in C(X_{\mathrm{new}})\}\ge\frac{k}{n+1}\ge 1-\alpha.
$$

The theorem is not a lower bound for an arbitrarily selected subset of cases,
conditional on features, on a particular week or on successful calls after
arithmetic failure. The formal unavailable case is not published as an infinite
interval by this API. Time ordering and a gap reduce leakage but do not prove
exchangeability. Correlated horizons, changes in regimes, incomplete labels
and adaptive selection can violate assumptions. Do not tune alpha on the same
held-out report used to make a claim. Coverage is not an estimate of the chance
that a particular interval is correct, or evidence of profit or safety.

Independent references: [Romano, Patterson and Candès, Conformalized Quantile
Regression](https://arxiv.org/abs/1905.03222) (signed CQR is not this score);
[Gibbs and Candès, Adaptive Conformal Inference Under Distribution
Shift](https://arxiv.org/abs/2106.00170) (online adaptation is outside this package).

## 5. Public API and ownership

| Symbol | Contract |
| --- | --- |
| `Fraction{Num,Den uint32}` | Exact nominal error, strictly between zero and one. |
| `Bounds{Lower,Upper float64}` | Finite inclusive endpoints, ordered; `[0,0]` is valid. |
| `Example{Base Bounds, Target float64}` | Frozen base forecast and admitted mature target. |
| `Plan{Alpha Fraction,MaxRows int}` | Explicit configuration, no implicit defaults. |
| `Plan.Rank(count int) (int,error)` | No-allocation exact count preflight, including `count+1`. |
| `Calibration` | Private scalar snapshot, value-copyable and immutable through public APIs. Zero value is invalid. |
| `Fit(ctx, examples, plan) (*FitResult,error)` | Canonical calibration, complete diagnostics or nil/error. |
| `Apply(ctx, model, predictions) (*IntervalResult,error)` | Canonical expansion, complete original-order result or nil/error. |
| `ApplyOne(ctx, model, prediction) (Bounds,bool,error)` | One-row Apply followed by At(0). |
| `ApplyPoint(ctx, model, prediction) (Bounds,bool,error)` | Equal-endpoint adapter to ApplyOne. |
| `(*IntervalResult).At(i) (Bounds,bool)` | Nil-safe value access, checks Count and current slice length. |
| `(*FitResult).IsNil()`, `(*IntervalResult).IsNil()` | Structural nilability; pointer presence, not model readiness. |
| `MaxRowsLimit` | Inclusive maximum supported Plan.MaxRows. |

`FitResult.Model` is independent of public diagnostic fields `Count`, `Rank`,
`Finite`, `Radius`, `Below`, `Equal`. Editing those fields cannot change the
model. Replacing the Model field itself of course replaces that value; retain a
separate copy when needed. A finite successful Apply returns caller-owned
`Intervals` with `Count` entries, including a non-nil empty slice for zero
predictions. An unavailable Apply fully validates input but returns nil
`Intervals` and original `Count`. `At` returns `(Bounds{},false)` for nil,
unavailable or invalid index; true for an accessible `[0,0]`. It does not
revalidate caller-edited bounds. Shallow result copies alias the exported slice;
independent applications do not. Concurrent reads of immutable Calibration and
stable inputs are safe. Concurrent caller mutation of a borrowed input or a
shared result is unsupported. No input slice or score buffer is retained.

## 6. Error precedence, cancellation and resource limits

Fit: nil context -> pre-existing context error -> plan -> nonempty count -> row
limit/exact rank -> scratch bytes -> all rows (Base then Target) -> score
arithmetic -> private sort/ties -> publication. Apply: nil context ->
pre-existing context error -> model -> row and byte budget -> all predictions ->
endpoint arithmetic -> publication. A later malformed target or bound therefore
beats an earlier potential arithmetic overflow. Within numerical work, the
first failure in original row order wins; Apply evaluates lower before upper.

| Sentinel | Meaning |
| --- | --- |
| `ErrNilContext` | Missing context interface. |
| `ErrPlan` | Invalid fraction or MaxRows, or negative Plan.Rank count. |
| `ErrEmpty` | Zero calibration count. Not an empty Apply error. |
| `ErrBudget` | Row limit exceeded or payload bytes not representable as native int. |
| `ErrBounds` | Non-finite or inverted bounds, original source index. |
| `ErrValue` | Non-finite target, original source index. |
| `ErrNumeric` | Non-finite prescribed arithmetic or directed result; defensive rank-range guard cannot fail for admitted inputs. |
| `ErrModel` | Invalid/unpublished or inconsistent Calibration. |

Use `errors.Is`, including for `context.Canceled` and `context.DeadlineExceeded`.
Row errors wrap the sentinel with the zero-based original index, not forecast or
target values. All errors return nil canonical results; wrappers return false
and zero bounds with the same error. A context is checked at entry, at phase
boundaries, at indices 0,256,... in every sequential pass, immediately before
and after standard sorting, and before publication. The sort itself is not
interruptible. Unusable typed-nil context implementations are unsupported.

| Operation | Time | Storage |
| --- | --- | --- |
| Plan.Rank | O(1) | O(1), no allocation |
| Fit | O(n log n) worst case | 8n scratch payload bytes, O(1) retained model/diagnostics |
| Apply finite | O(m) | 16m output payload bytes plus O(1) metadata/scratch |
| Apply unavailable | O(m) validation | O(1), no interval payload |
| ApplyOne / ApplyPoint | O(1) | O(1), delegates to canonical one-row allocation |
| At / IsNil | O(1) | O(1), no allocation |

Row and representable-byte checks precede allocation, including for unavailable
Apply. MaxRows is not a heap or latency guarantee; allocator overhead, input
storage and fixed metadata are outside the payload estimate. Do not use a
huge hypothetical Plan.Rank count as evidence of sufficient memory.

## 7. Complete runnable example

The following small witness is deliberately separate from the five operational
package examples. Run from a module using a reviewed revision containing
`ml/conformal`. The full output is deterministic; no third-party dependencies
or network datasets are needed.

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/ml/conformal"
)

func run() error {
    ctx := context.Background()
    rows := []conformal.Example{{Target: -2}, {Target: 0}, {Target: 1}, {Target: -1}}
    for _, alpha := range []conformal.Fraction{{Num: 2, Den: 5}, {Num: 1, Den: 5}, {Num: 1, Den: 10}} {
        plan := conformal.Plan{Alpha: alpha, MaxRows: 4}
        fit, err := conformal.Fit(ctx, rows, plan)
        if err != nil { return err }
        bounds, ok, err := conformal.ApplyPoint(ctx, fit.Model, 3)
        if err != nil { return err }
        fmt.Printf("alpha=%d/%d rank=%d finite=%t", alpha.Num, alpha.Den, fit.Rank, ok)
        if ok {
            fmt.Printf(" interval=[%.0f,%.0f]", bounds.Lower, bounds.Upper)
        }
        fmt.Println()
    }
    return nil
}

func main() {
    if err := run(); err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
}
```

```text
alpha=2/5 rank=3 finite=true interval=[2,4]
alpha=1/5 rank=4 finite=true interval=[1,5]
alpha=1/10 rank=5 finite=false
```

The [five operational examples](../ml/conformal/example_test.go) use engineered
records with explicit units and complete output. They are not field studies.

| Example | Useful independent evidence |
| --- | --- |
| Cold-chain temperature | 12 calibration and 12 control checkpoints, point vs interval inspection decisions frozen before outcomes, observed coverage 2/12 vs 10/12, mean conformal width 3 C, missed threshold events 3/4 vs 1/4. Not a product-safety certification. |
| Delivery windows | 12 zero-distance calibration records, zero finite radius; six heterogeneous future windows preserved, held-out coverage 5/6, three staffing requests. |
| Rare error level | 16 completed pilot drills, rank 17 for alpha=1/100; 99 is the smallest attainable count, not proof of reliability. |
| Delayed meter labels | 12/16 admitted calibration records; two unresolved test labels; revised future target changes retrospective coverage without changing earlier intervals or radius. |
| Inventory ties | 16 mature counts, rank 13, radius 2, Below=6 and Equal=7; explicit reserve quantities rather than a stockout probability. |

## 8. Chronological composition and experiment protocol

Use `walkforward.Split` on caller-owned scheduled observations with a fixed
risk endpoint and label availability. Train Ridge or another regressor on
Train/CanScore. Optional hyperparameter selection is inside training or on a
separate tuning period before calibration. Freeze weights and feature transforms.
Publish calibration predictions before joining Calibration/CanScore targets.
Only the admitted mature records become `conformal.Example`. Fit with a
predeclared exact Alpha and MaxRows. On Test/CanIssue, use the same frozen
regression and Calibration; never expose test labels or outcome-dependent
admission reasons to prediction/selection. Score on common mature Test/CanScore
indices after joining actual targets. Gaps cover the maximum risk horizon and do
not extend the previous maturity cutoff. Preserve scheduled, issuable, scored
and missing counts independently.

For a fixed-horizon experiment in `internal/entrytrial/train.go`, keep all
integration policy in the application. This guide specifies a proposed adapter
protocol, not a change to that private file or a claim about its current API.

| Stage | Required evidence |
| --- | --- |
| Register | Dataset/source revision, target ID, nominal vs realized quantity, horizon, model ID, train/tune/calibration/test cuts, alpha, costs, fixed-width baseline, selection policy and stopping rule fixed before test. |
| Issue | Frozen base and calibrated bounds per episode, original indices, maturity-independent eligibility, exact rank and radius or refusal; no output substituted for missing labels. |
| Score | Common eligible matured labels; report closed coverage before and after each policy's selection with explicit numerator and denominator; report unresolved labels and refusals separately. |
| Width | Mean and nearest-rank p90 width on finite issued intervals; state denominator, do not turn unavailable widths into zero. |
| Execution | Compare net outcome on the same nominal 100 USDT task separately from actual executed quantity; account for fills, fees, latency, open obligations and unknown exits; never impute absent exits as zero. |
| Decision | Compare point, predeclared constant-width and conformal policies under identical costs and calendar blocks. Zero selections, excessive width, insufficient coverage or unknown outcomes can invalidate a proposed policy. |

`Finite=false` withholds a new model-based entry in such an experiment; it does
not close existing obligations. `ErrNumeric` is a separate failure, requiring
its own diagnostics and operational response. A valid rank, marginal coverage,
positive nominal forecast or no entries never proves profitable execution.
Evaluate sensitivity to missing labels and regime shifts on prespecified
calendar blocks that preserve overlapping horizons. No private monetary or
risk thresholds belong in the library.

## 9. Verification and replay

```sh
gofmt -l ml/conformal
go vet ./ml/conformal
go test ./ml/conformal -count=1
go test -race ./ml/conformal -count=1
go test ./ml/conformal -run '^Example' -count=1 -v
go test ./ml/conformal -covermode=atomic -coverprofile=conformal.cover -count=1
go tool cover -func=conformal.cover
go test ./ml/conformal -run '^$' -bench 'Benchmark(Fit|Apply)' -benchmem -count=3
go test ./ml/conformal -run '^$' -fuzz '^FuzzOutwardBounds$' -fuzztime=10s
go test ./ml/conformal -run '^$' -fuzz '^FuzzCalibrationScore$' -fuzztime=10s
golangci-lint run ./ml/conformal/...
```

Use the toolchain specified by the root `go.mod` and the linter version pinned
by CI. Compute file and package coverage from statement weights in a fresh
profile; `go tool cover -func` alone is not the per-file gate. Files with no
instrumented statements are N/A. Require at least 92% for each instrumented
file and the package, not rounded percentages. Defensive branches impossible
for valid inputs should not be made reachable through unsafe fixtures or
production test exports. Independent rational/integer oracles, exhaustive
small leave-one-out tests, deterministic cancellation, detached-result tests,
race and fuzz are additional evidence; statement coverage alone does not prove
mathematics or branch coverage. Benchmarks measure equal, nearly ordered and
mixed score regimes at 100, 10,000 and 1,000,000 rows, and separate unavailable
Apply; compare allocations and runtime on the same hardware and toolchain.

No calibration serialization format is exposed. Retain caller-owned immutable
calibration cohort, exact Plan, regression/version identity, schema, units,
source revision and arithmetic/library version. Replay Fit on those inputs,
verify count/rank/radius/ties and compare issued outputs before resuming. A
change to weights, horizon, label or cost definition requires a new calibration.
