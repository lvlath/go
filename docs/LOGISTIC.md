<!-- LOGISTIC.md | github.com/lvlath/go/ml/logistic | Regularized binary probabilities, prior anchoring and frozen inference | implemented on main; not a historical v1.0.0 API | AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran -->
# Logistic regression: regularized binary event probabilities

**Import:** `github.com/lvlath/go/ml/logistic`

**Source contract:** [doc.go](../ml/logistic/doc.go) · [API](../ml/logistic/api.go) · [types](../ml/logistic/types.go) · [executable examples](../ml/logistic/example_test.go)

**Scope:** one binary target, one immutable fitted affine predictor, explicit mean-loss L2 and optional balanced intercept anchoring.

**Status:** implemented on `main`; pin a reviewed revision containing this package. The historical `v1.0.0` tag does not contain it.

## 1. Choose the mathematical objective before the model

`logistic` estimates the probability of a single specified event from already prepared numerical features. It is useful for payment dispute review, equipment overload diagnostics, binary execution-feasibility research, and the probability of a later target being observed before a stop. Those are different targets, even when they share the same features.

| Need | Owning package / boundary |
| --- | --- |
| A continuous target and full-rank linear regression | [OLS](OLS.md) |
| A continuous target and slope regularization | [Ridge](RIDGE.md) |
| A binary target with explicit slope regularization and rare-class anchoring | `logistic` |
| A fixed differentiable scalar objective defined by the caller | [LBFGS](LBFGS.md) |
| Fit-only population or sample scaling | [Stats](STATS.md), with an explicit caller policy |
| Causal label admission and evaluation windows | [WalkForward](WALKFORWARD.md) and the caller's evidence adapter |
| Paired Brier loss and reliability diagnostics | [ForecastScore](FORECASTSCORE.md) |

No feature fitting, automatic intercept column, imputation, class balancing by resampling, multiclass model, confidence interval, hyperparameter search, decision threshold, online update, or post-fit calibration is supplied. The package cannot determine whether a timestamped feature or label was actually available, whether a modeled fill occurred, or whether a financial action is appropriate.

The **actual algorithm import** is `ml/logistic -> optim/lbfgs`. All other connections in this guide are caller-side artifact flow. No graph or dense matrix is required by the logistic kernel.

## 2. Statistical contract

Let `n=Rows`, `d=Cols`, `k` be the real positive-label count, `b` the intercept, `w` the slope vector, `a=BalancedPriorMass`, and `lambda=L2`. Natural logarithms are used; the Bernoulli loss is measured in nats. Features have caller-declared units and order; the logit is dimensionless. Lambda applies to the supplied slope coordinates, not to coefficients converted back to some other feature basis.

$$
z_i=b+x_i^T w,\qquad \ell(z,y)=\max(0,z)-yz+\log1p(e^{-|z|}),
$$

$$
J(b,w)=\frac{\sum_{i=1}^n\ell(z_i,y_i)+a\ell(b,1/2)}{n}+\frac{\lambda}{2}\|w\|_2^2.
$$

![Objective](https://latex.codecogs.com/svg.image?J%3D%28%5Csum_i%5Cell%28z_i%2Cy_i%29%2Ba%5Cell%28b%2C1%2F2%29%29%2Fn%2B%5Clambda%5C%7Cw%5C%7C%5E2%2F2)

The balanced prior is equivalent to two zero-feature rows with labels 0 and 1, each of weight `a/2`. It is **not** a pair of additional observed events, a replacement for missing labels, or a post-fit mixture with the historical event rate. Its contribution is intercept-only. Neither the prior nor L2 changes `Rows` or `Positives`.

### 2.1. Why the real-row denominator matters

If the loss numerator were divided by `n+a` while the same lambda were retained, multiplying the wrong objective by `(n+a)/n` would yield the intended mean data term but the effective penalty `lambda*(1+a/n)`. For `n=4`, `a=1`, this is a 25% change in the penalty. The minimizer generally changes; matching another library's named `C` or regularization parameter is not a substitute for matching equations.

The intercept is not penalized: the penalty has coordinates `w[0]...w[d-1]` in mathematics and coefficient slice indices `1...d` in Go. The Go index 0 is always `b`.

### 2.2. Initialization, rare outcomes and existence

$$
w^{(0)}=0,\qquad b^{(0)}=\log(k+a/2)-\log(n-k+a/2),\qquad p^{(0)}=\frac{k+a/2}{n+a}.
$$

The denominator `n+a` in the *initial probability* is correct; it is not the denominator of the objective. With both classes observed, the loss anchors the intercept. With a single class and `a=0`, the infimum is approached by sending the intercept toward the corresponding infinite logit: `Fit` rejects the problem with `ErrSingleClass`. With `a>0` the balanced term grows for either intercept direction. A positive lambda bounds slope growth. Hence the admitted mathematical objective is coercive and strictly convex; it has a unique finite minimizer in real arithmetic. A finite-budget numerical solve can still fail.

For example, the quadratic form of the real-arithmetic Hessian for a direction `(u,v)` is

$$
\frac{1}{n}\sum_i p_i(1-p_i)(u+x_i^T v)^2+\frac{a}{n}p_b(1-p_b)u^2+\lambda\|v\|_2^2,
$$

where `p_b=sigma(b)`. Every finite real logit has strictly positive Bernoulli curvature. The expression is positive for nonzero directions, even for a rank-deficient design, because lambda is strictly positive. The implementation never constructs this Hessian.

For four real zero-feature rows with `a=1`, the stationary solution has zero slopes:

| Labels | Probability | SingleClass | Notes |
| --- | ---: | --- | --- |
| 0000 | 0.1 | true | Finite anchored intercept |
| 1000 | 0.3 | false | Mixed sample |
| 0011 | 0.5 | false | Objective = `1.25*ln(2)` |
| 0111 | 0.7 | false | Mixed sample |
| 1111 | 0.9 | true | Finite anchored intercept |

With nonzero feature rows, the optimizer can change the initial intercept and slopes. `SingleClass=true` is a warning about observed class support, not proof that the prediction equals the initial probability or that the prior is empirically calibrated.

## 3. Stable value and gradient

Compute the sigmoid with a nonpositive exponential argument:

$$
\sigma(z)=\begin{cases}1/(1+e^{-z}),&z\ge0,\\ e^z/(1+e^z),&z<0.\end{cases}
$$

The binary loss is softplus of `(1-2*y)*z`. For a positive label use the residual `-sigma(-z)`, not `sigma(z)-1`:

$$
e_i=\begin{cases}\sigma(z_i),&y_i=0,\\-\sigma(-z_i),&y_i=1,\end{cases}\quad
\partial_bJ=\frac{\sum_i e_i+a(\sigma(b)-1/2)}{n},\qquad
\partial_{w_j}J=\frac{\sum_i e_ix_{ij}}{n}+\lambda w_j.
$$

The prior loss is `abs(b)/2 + log1p(exp(-abs(b)))`. The centered prior derivative is evaluated as a signed ratio with `-expm1(-abs(b))` in the numerator and `1+exp(-abs(b))` in the denominator; scaling by `a/2` occurs before division. This avoids premature subtraction/halving near zero.

| Counterexample | Required behavior |
| --- | --- |
| `z=40, y=1` | Residual about `-4.2483542553e-18`, not zero |
| `z=1000, y=0` | Loss 1000, probability may round to 1 |
| `z=-1000, y=1` | Loss 1000, probability may round to 0 |
| `z=0` | Probability 0.5; strict margin condition fails |

Binary64 ordinary arithmetic is compensated, not universally correctly rounded. The predictor begins with the intercept and accumulates products in original column order. The objective and each derivative use Neumaier reductions in original row order. A nonfinite intermediate or a product of nonzero operands rounded to zero flags the affected scalar for `math/big.Rat` replay from its original binary64 operands. Final normalization to zero after a nonzero sum also requests replay. Exceptional derivative reductions share one row scan and the same predictor. The complete affected expression is rounded once at its publication boundary; transcendental terms remain rounded `math` outputs. Wide intermediate products may cancel to a finite result. Unrepresentable required final scalar gives `ErrNumeric`; wide replay is not arbitrary-precision transcendental evaluation. Finite subnormals and both signs of zero are admitted; final rounding to zero is permitted.

Never clamp a logit, recover a logit as `log(p/(1-p))` from a rounded endpoint, or add epsilon to the published probability. If the caller needs logit-space loss, retain `PredictionResult.Logit` and use the stable loss expression. `PredictProbability` intentionally discards this diagnostic.

## 4. Public API and result semantics

```go
func Fit(ctx context.Context, data Data, plan Plan) (*FitResult, error)
func FitL2(ctx context.Context, data Data, l2 float64) (*FitResult, error)
func (m *Model) Predict(ctx context.Context, row []float64) (*PredictionResult, error)
func (m *Model) PredictProbability(ctx context.Context, row []float64) (float64, error)
func (m *Model) Coefficients() ([]float64, error)
func (r *FitResult) IsNil() bool
func (r *PredictionResult) IsNil() bool
func (m *Model) IsNil() bool
```

| Input | Domain and ownership |
| --- | --- |
| `Data.Rows` | 1..1,000,000 real observations |
| `Data.Cols` | 1..4096 features, no intercept column |
| `Data.X` | `Rows*Cols` finite float64 cells, row-major, at most 16,777,216 cells (128 MiB); borrowed read-only for Fit |
| `Data.Y` | `Rows` uint8 labels, each 0 or 1, borrowed read-only |
| `Plan.L2` | Finite `[1e-12,1e6]`; positive slope penalty in mean-loss units |
| `Plan.BalancedPriorMass` | Zero or finite `[1e-9,1e6]`, equivalent real rows |
| Prediction row | Exactly `Cols` finite values, same feature basis and units, borrowed read-only |

There are no implicit defaults; the zero Plan is invalid. `FitL2` selects `BalancedPriorMass=0` explicitly and preserves the full `FitResult`/error. `PredictProbability` delegates to `Predict`; zero with an error is not an event probability. Choose `Fit` when the prior is positive or when configuration must be recorded in full. No configurable optimizer, coefficient constructor, or serialization is exposed.

| `FitResult` field | Meaning on success |
| --- | --- |
| `Model` | Non-nil immutable affine predictor; does not retain X or Y |
| `Objective` | Recomputed regularized mean objective in the supplied feature basis |
| `GradientInf` | Recomputed maximum absolute gradient coordinate, inclusive bound `1e-8` |
| `MaxAbsLogit` | Maximum absolute logit over the real training rows |
| `Iterations` | Accepted L-BFGS steps, excluding start, 0..200 |
| `Evaluations` | Actual solver callback calls, including start, 1..2001; excludes post-check and diagnostic scans |
| `Positives`, `Rows` | Real label-one count and sample size |
| `SingleClass` | All real labels agree; success then requires positive prior |
| `StrictlySeparatedAtFit` | Both classes exist and every real signed margin `(2*y-1)*z` is strictly positive; a false flag is not proof that no other separator exists |

`PredictionResult.Logit` is the finite affine predictor; `Probability` is the rounded sigmoid in `[0,1]`. Both are detached scalars. `Coefficients` returns a fresh length-`d+1` copy `[b,w0,...,w(d-1)]` on every call. `IsNil` implements pointer presence, including typed nil in an interface; a non-nil zero model still returns `ErrNilModel`. A zero `FitResult` or `PredictionResult` is not an initialized success artifact. Models permit concurrent read-only inference without locks; callers must synchronize mutation of their exported result fields and must not mutate a borrowed row during a call. Refitting returns a new model, not an in-place update.

## 5. Validation, error precedence and cancellation

The following order is observable. Never change to an all-labels-first scan: an invalid feature in an earlier row precedes an invalid label in a later row.

| Stage | Fit failure |
| --- | --- |
| 1 | `ErrNilContext`, then the original `ctx.Err()` |
| 2 | `ErrInvalidPlan` (nonfinite/out-of-range L2 or prior) |
| 3 | `ErrBadShape` (nonpositive dimensions) |
| 4 | `ErrResource` (row, column or cell cap, using division before multiplication) |
| 5 | `ErrBadShape` (slice length mismatch) |
| 6 | Per row in original order: cancellation, `ErrLabel` before left-to-right finite feature admission (`ErrNaNInf`) |
| 7 | `ErrSingleClass` (one class and zero prior), then admission cancellation check |
| 8 | `ErrSolver` joined with the real optimizer failure, including callback and cancellation causes |
| 9 | `ErrNumeric` or original context error from independent verification, final diagnostics or publication |

Prediction admission is context -> model readiness -> row length -> finite cells. Computation may return `ErrNumeric` or context error before publication. `Coefficients` requires a fitted model and has no context parameter. Use `errors.Is`, not string matching; one solver error may classify as `ErrSolver`, a dependency sentinel and a callback cause simultaneously. No failed operation publishes a partial result. Cancellation is cooperative, checked at evaluation boundaries, within scans at intervals of at most 1024 logical elements and before publication; this is not a wall-clock deadline guarantee.

## 6. Solver, verification and memory

The statistical objective stays in `impl_loss.go`; `impl_exact.go` handles exceptional scalar replay. `impl_fit.go` alone calls the real `optim/lbfgs.Minimize`. Its fixed profile is:

| History | MaxIterations | MaxEvaluations | MaxTrials | GradInfTol | C1 | C2 | MaxStep |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 200 | 2001 | 40 | 1e-8 | 1e-4 | 0.9 | 64 |

History bounds retained correction pairs; line search uses strong Wolfe and explicit trial/step budgets. A stationary initial point requires no accepted step. Success means a verified *computed* stationary point, not exact minimization or useful held-out calibration. Even strict mathematical convexity does not imply a fixed absolute gradient tolerance is achievable on every admitted input.

```text
 Caller-prepared Data + Plan
              │
              ▼
     ┌─────────────────┐
     │ Ordered admission│
     └────────┬────────┘
              ▼
      Analytical start
              │
              ▼
     ┌────────────────────┐     actual Go import
     │ logistic evaluator  │───────────► optim/lbfgs
     │ loss + full gradient│◄─ callback ─ bounded Wolfe search
     └────────┬───────────┘
              ▼
     Detached point + solver gradient
              │
              ▼
     Independent same-kernel evaluation
     compare J, all g coordinates, norm
              │
              ▼
     Real-row margin diagnostics + cancellation
              │
              ▼
        Immutable Model + FitResult
```

The independent evaluation uses fresh gradient output and reset reductions; it is separate from the solver's callback accounting. The returned objective, each gradient coordinate and infinity norm must agree numerically with the solver artifact; the recomputed norm must be at most the fixed tolerance. Only then are final margin diagnostics computed and the detached coefficients published. On any failure retain only a previously successful, externally validated model; the failed Fit never supplies a substitute.

Ordinary time is `O(E*n*d + I*m*d + n*d)`, where `E` counts evaluations, `I` accepted steps, and `m=8`. Bounded line-search candidate vector operations cost O(d) each. The last term includes validation, verification and final diagnostics. Ordinary workspace is `O((m+1)*d)`, excluding borrowed `X,Y`, allocator overhead and exact rational scratch. At the maximum admitted dimension, the conservative coefficient/solver/accumulator payload bound in [validators.go](../ml/logistic/validators.go) is 1,016,184 bytes. The borrowed X cap is 128 MiB, not a cap on process RSS. No dense `X^T X`, Hessian, or augmented design is allocated. Replay of `k` affected derivative coordinates adds a shared `O(n*d)` logit scan and `O(n*k+d)` wide operations and `O(k)` rational accumulators; limb work is variable precision. Predict costs O(d) ordinary time/O(1) ordinary scratch; Coefficients copies O(d) values.

## 7. Executable use: anchored zero-event week

This minimal law-demo is complete and intentionally uses zero prepared features; it is not a replacement for the larger examples below.

```go
package main

import (
    "context"
    "errors"
    "fmt"

    "github.com/lvlath/go/ml/logistic"
)

func main() {
    ctx := context.Background()
    data := logistic.Data{Rows: 4, Cols: 1,
        X: []float64{0, 0, 0, 0}, Y: []uint8{0, 0, 0, 0}}
    result, err := logistic.Fit(ctx, data, logistic.Plan{L2: 0.05, BalancedPriorMass: 1})
    if err != nil {
        fmt.Println("fit:", err)
        return
    }
    prediction, err := result.Model.Predict(ctx, []float64{0})
    if err != nil {
        fmt.Println("predict:", err)
        return
    }
    rejected, err := logistic.FitL2(ctx, data, 0.05)
    fmt.Printf("p=%.1f single_class=%t unanchored_rejected=%t\n",
        prediction.Probability, result.SingleClass,
        rejected.IsNil() && errors.Is(err, logistic.ErrSingleClass))
}
```

Output: `p=0.1 single_class=true unanchored_rejected=true`.

### 7.1. Operational examples

All observations in [example_test.go](../ml/logistic/example_test.go) are deterministic engineered fixtures with documented units, not measured payment, industrial, or exchange outcomes. The examples execute the real library API and provide full stable output.

| Example | Scenario and evidence |
| --- | --- |
| `ExampleFit_rarePaymentDisputes` | 16 authorized transactions, 1 dispute; routine/stressed review ranking |
| `ExampleFit_zeroFillWeek` | 14 matured zero-fill probes; no-prior refusal, anchored p=1/30 at zero slopes |
| `ExampleFitL2_coolingOverload` | 14 thermal episodes; finite regularized separation and new operating points |
| `ExampleModel_Predict_frozenDispatchScale` | 16 warehouse shifts; frozen population scaling, constant-column and clipping policy, future-suffix invariance |
| `ExampleModel_Predict_parallelServiceRegions` | One frozen service model, independent concurrent region predictions, ordered output |
| `ExampleFit_maturedExecutionHoldout` | 20 admitted of 22 historical probes, 8 later outcomes; training-frequency baseline, paired Brier and frozen coefficients |

```sh
go test ./ml/logistic -run '^Example' -count=1 -v
go test -race ./ml/logistic -run '^Example' -count=10
```

The execution-holdout fixture yields model Brier `0.121667` and training-frequency baseline Brier `0.250000` on eight common later rows. Three cross the predeclared 0.60 threshold and all three have observed positive fixture labels. Two immature training labels were excluded. These are reproducible scenario results, not a claim of live-market skill, realized executions, profitability or adequate statistical sample size.

## 8. Temporal composition and independent evaluation

```text
 Decision-time source evidence + later label availability
                              │
                              ▼
                    caller / walkforward.Split
                       ┌──────┴────────┐
                       ▼               ▼
              Mature training       Later issue rows
              CanScore=true         CanIssue=true
                       │               │
                  Fit transforms       │
                  logistic.Fit         │
                       └── frozen ────► Predict
                                        │
                                saved probabilities
                                        │
                          later matured common labels
                                        │
                                        ▼
                           forecastscore.ScoreBinary
```

`walkforward.Observation` carries `Issue`, exclusive `HorizonEnd`, `FeaturesReady/At`, and `LabelReady/At`. `Split` returns ordered `Admission` records with Role, Reason, CanIssue, and CanScore. The adapter collects admitted Train rows for fitting. It must maintain episode keys, source revisions, label target/horizon, feature order/units and model version outside `logistic`; a `Data` slice has no timestamp fields. Do not use a test label to prepare training features or scale. Predictions can be issued before labels mature; scoring is later. Missing labels are not binary zero. A changed holdout label must not change a previously fitted model or saved forecast.

On a later scoring window the caller can populate `forecastscore.BinaryRow` with Model and Baseline probabilities, Event, and three independent flags ModelValid, BaselineValid, EventValid. `forecastscore.ScoreBinary(ctx, rows, bins)` returns a value Result with `Paired`, `Included`, `Defined`, `Model`, `Baseline`, and `Gain`. Inspect definition and common cohort before comparing Brier or reliability. Use a baseline fixed from training, not the final window frequency. See [FORECASTSCORE.md](FORECASTSCORE.md) and the independent [binary forecast audit](../examples/binary_forecast_audit.go).

The separate [ml/isotonic](ISOTONIC.md) package fits a nondecreasing map from frozen scalar scores to binary probabilities. Fit it only on a subsequent disjoint matured calibration cohort and apply it unchanged to an even later scoring cohort. Logistic still owns classifier training only. Freeze interpolation and boundary policy before test outcomes, retain `Outside`, and compare the same admitted rows through `forecastscore`; strict log loss remains a caller-side metric.

## 9. Migration from Newton and V23 compatibility

The intended comparison uses exactly the previous feature adapter and objective, not merely the same model name. If the previous Newton implementation minimizes the sum form

$$
F_{old}=\sum_i\ell(z_i,y_i)+a\ell(b,1/2)+\frac{n\lambda}{2}\|w\|_2^2=nJ,
$$

then `grad(F_old)=n*grad(J)`, and the real minimizers coincide. The old Euclidean gradient criterion and the new infinity criterion have different units and norms: for `q=d+1`, `||g||inf <= ||g||2 <= sqrt(q)*||g||inf`. Compare both norms in a declared basis; do not copy a numeric tolerance across solvers without conversion. Neither a smaller training loss nor a smaller count of steps establishes superiority.

For a compatibility run with the legacy application contract: keep 2..10,000 rows, 1..7 features, finite `abs(x)<=1e6`, and fully available binary labels. Set `a=1`, `lambda=0.05`. Fit the population Center and Scale only on the admitted training window, then apply `(x-Center)/Scale` with clipping to `[-5,5]`; if `Scale<=1e-12`, return zero for that column even when an inference value differs from the training constant. This preprocessing is caller-owned and is **not** logit clipping.

`stats.FitPopulationStandardizer` supports `RejectConstant` and `UnitScaleConstant` based on exact constant variance. With training `[4,4,4,4]` and inference value 6, UnitScaleConstant yields 2, while the compatibility adapter yields 0. A nonconstant column with population scale at or below `1e-12` is also zeroed only by the legacy policy. Do not replace the adapter without a separate threshold/constant-column comparison. The package tests and dispatch example exercise the legacy threshold; they are not a replacement for a historical application comparison.

For private application reproduction, compare the exact admitted rows and transformations in `internal/calibration/model.go`, `cmd/calibrate22/main.go`, `scripts/study_v22.py` and `scripts/trial_v23.py`. Preserve the externally mixed prior/observed-frequency postprocessing separately from the mathematical intercept prior. Save versioned new results, probability deltas, both gradient norms and every decision change at 0.5 and 0.6, without overwriting `scripts/pins_v23.json`. The private sources and historical fixtures were not available for this guide's verification. The 12 independent synthetic Newton comparisons establish the sum/mean equivalence on bounded cases, not actual V23 reproduction. Retain the working Newton for small matrices unless measured timing, memory and probability-equivalence evidence supports migration; L-BFGS is attractive for wider designs because it avoids the dense Hessian.

## 10. Verification and performance workflow

```sh
go test ./ml/logistic -count=1 -v
go test -race ./ml/logistic -count=1
go vet ./ml/logistic
golangci-lint run ./ml/logistic/...
go test ./ml/logistic -count=1 -covermode=atomic -coverprofile=logistic.cover
go tool cover -func=logistic.cover
GOMAXPROCS=1 go test ./ml/logistic -run '^$' -bench . -benchmem -count=5
```

The external tests include analytic single-class probabilities/objective, independent bisection of the separated slope, central finite differences, 12 small dense Newton fixtures using `n*J`, row/prior replication, extreme actual training logits, the observable positive-label tail at 40, wide rational replay, ordered errors, cancellation, solver cause retention, ownership, typed nil, concurrent reads and fuzzed shape. The dense oracle belongs only in tests. Coverage requires at least 92% by instrumented statement weight for the package and each executable file; files without instrumented statements are N/A. A high percentage is not proof of numerical correctness. Record actual exit codes and the selected Go version, including failed/unavailable checks, rather than claiming CI completion from this guide.

Benchmarks cover Fit at 365x5, 10,000x7 and 4096x128, and separate single-row Predict at 7 and 128 features. Setup verifies a successful solve outside the timed region; report `evaluations/op`, `B/op`, `allocs/op`, gradient min/max and time with CPU, architecture, Go version, GOMAXPROCS and repeat count. Compare the same fixture and objective before attributing a change to an optimizer. Variable-precision replay and ill-conditioned problems may be much more expensive than these ordinary-path shapes.

## 11. Common misuse checklist

- Do not insert an intercept column, normalize by `n+a`, penalize `b`, or compute a positive-label residual using a rounded probability minus one.
- Do not assign a default probability 0.5 after `ErrSingleClass`, or treat unknown outcomes as observed zeros.
- Keep `SingleClass`, `GradientInf`, and `Evaluations` when reviewing a model; `IsNil` is not a convergence certificate.
- Do not refit transforms, tune thresholds or choose the prior using the final score window. Preserve logit for endpoint-safe diagnostics.
- Never interpret strict training separation, synthetic Brier gain, or an execution-feasibility probability as evidence of realized return or safe execution.

See [Tutorial](TUTORIAL.md#logistic-foundations), [FAQ](FAQ_%26_TIPS.md#logistic-faq), [package index](README.md) and [composition maps](PACKAGE_COMPOSITION.md#3-numeric--machine-learning).
