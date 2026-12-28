<!--
File: docs/LBFGS.md
Package: github.com/lvlath/go/optim/lbfgs
Purpose: smooth unconstrained optimization, mathematical derivation, executable use and failure diagnostics.
Contract status: public API implemented on main; the selected revision's source defines the contract.
Scope: fixed differentiable objective, complete analytic gradient, limited-memory BFGS and strong Wolfe bisection; no constrained or stochastic optimization.
License: SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# LBFGS: bounded-memory smooth unconstrained minimization

[Package charter](../optim/lbfgs/doc.go) · [Public API](../optim/lbfgs/api.go) · [GoDoc](https://pkg.go.dev/github.com/lvlath/go/optim/lbfgs) · [Executable examples](../optim/lbfgs/example_test.go) · [FAQ](FAQ_%26_TIPS.md#lbfgs-faq)

## Contents

1. [Purpose and solver selection](#lbfgs-purpose)
2. [API, explicit plan and input admission](#lbfgs-api)
3. [Objective and result ownership](#lbfgs-ownership)
4. [Inverse-Hessian approximation and bounded history](#lbfgs-history)
5. [Strong Wolfe state machine](#lbfgs-search)
6. [Numerical range, rounding and failure](#lbfgs-numeric)
7. [Counters, memory and complexity](#lbfgs-resources)
8. [Executable use and engineering workflows](#lbfgs-examples)
9. [Independent regression comparison and model integration](#lbfgs-composition)
10. [Verification and release discipline](#lbfgs-verification)

<a id="lbfgs-purpose"></a>

## 1. Purpose and solver selection

`lbfgs` minimizes a scalar differentiable function over a finite-dimensional, unconstrained parameter space. The caller provides the function value and complete analytic gradient at the same point. The solver owns the search direction, step length, limited curvature history, resource admission and atomic publication. It does not own the data, feature normalization, statistical likelihood, regularization, parameter units, train/test split or deployment decision.

The success criterion is the computed gradient infinity norm, in the supplied parameter coordinates:

$$
\|\nabla f(x)\|_\infty = \max_i |g_i| \le \mathrm{GradInfTol}.
$$

![Gradient infinity norm stopping criterion](https://latex.codecogs.com/svg.image?%5C%7C%5Cnabla%20f%28x%29%5C%7C_%5Cinfty%5Cle%5Cmathrm%7BGradInfTol%7D)

Stationarity is **not** a certificate of a local or global minimum. For example, $f(x,y)=x^2-y^2$ has a stationary saddle at the origin; the solver returns a successful zero-iteration result there. A fitted model still requires independent validation. No relative objective-change, small-step or budget-exhaustion success rule exists.

| Mathematical task | Owning API | Why |
| --- | --- | --- |
| Smooth nonlinear calibration, regularized differentiable model loss | `lbfgs.Minimize` | Caller supplies fixed value and gradient; no dense inverse Hessian |
| Full-rank ordinary least squares | [`ols`](OLS.md) | Specialized QR, physical-unit fitted model |
| Positive-Lambda linear L2 regression | [`ridge`](RIDGE.md) | Augmented QR with explicit intercept and scaling policy |
| Linear systems, factorizations or least-squares matrix solve | [`matrix`](MATRICES.md) | Structured linear algebra; no general callback |
| Box constraints, nonsmooth L1, stochastic minibatches | Not supported by `lbfgs` | Need a different mathematical contract |

There is no implicit finite-difference gradient, scaling, constraint projection, L-BFGS-B, trust region, stochastic update, line-search restart, parallel callback, or cross-run curvature continuation. Existing econometric solvers are not replaced implicitly.

<a id="lbfgs-api"></a>

## 2. API, explicit plan and input admission

```go
import "github.com/lvlath/go/optim/lbfgs"

// The only minimization entry point:
// func Minimize(ctx context.Context, start []float64, fn Objective, plan Plan) (*Result, error)
```

`Objective` is `func(ctx context.Context, x, gradient []float64) (float64, error)`. `Plan` is passed by value. The following is an explicit reproducible configuration, **not a package default**:

```go
plan := lbfgs.Plan{
    History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40,
    GradInfTol: 1e-8, C1: 1e-4, C2: 0.9, MaxStep: 64,
}
```

| Plan field | Admitted domain (inclusive unless strict inequality is shown) | Effect |
| --- | --- | --- |
| `History` | int, 1..64 | Maximum retained $(s,y,\rho)$ pairs; not a minimum number of accepted steps |
| `MaxIterations` | int, 1..1,000,000 | Total committed steps, excluding the initial evaluation |
| `MaxEvaluations` | int, 1..10,000,000 | Actual callback attempts, including initial evaluation |
| `MaxTrials` | int, 1..256 | Candidates in one bracket+zoom search, including cached candidates |
| `GradInfTol` | finite, strictly positive | Absolute gradient tolerance in caller coordinates |
| `C1` | finite, $0<C_1<C_2$ | Sufficient decrease coefficient |
| `C2` | finite, $C_1<C_2<1$ | Strong curvature coefficient |
| `MaxStep` | finite, 1..$2^{30}$ | Cap on bracket expansion; not a displacement or trust-region bound |

A zero-valued or partially specified `Plan` is invalid. No field is inferred, clamped or replaced. Smaller `C2` demands stronger reduction of the absolute directional derivative; it does not directly change `GradInfTol`. Larger `History` may reduce callbacks but increases vector work and memory. Select budgets and tolerance against the same loss normalization, coordinate system and workload when comparing experiments.

### Admission precedence

All checks precede the first solver allocation and callback; the start vector is read left to right.

| Order | Check | Failure |
| --- | --- | --- |
| 1 | nil context interface | `ErrNilContext` |
| 2 | current `ctx.Err()` | original context error |
| 3 | nil objective function | `ErrNilObjective` |
| 4 | dimension 0, or dimension > 65,536 | `ErrBadShape`, `ErrResource`, respectively |
| 5 | all Plan fields and cross-field inequalities | `ErrInvalidPlan` |
| 6 | finite coordinates, including subnormals and either zero sign | `ErrNaNInf` |
| 7 | checked workspace size | `ErrResource` |
| 8 | final admission cancellation poll | original context error |

Cancellation is additionally polled at the start of each coordinate scan and every 1,024 coordinates. A custom context must implement the Go context contract; passing a broken typed-nil implementation is not supported. The resource gate checks representability, not available process RAM or runtime OOM recovery.

<a id="lbfgs-ownership"></a>

## 3. Objective and result ownership

### The callback contract

The caller must return the value and gradient of exactly the same fixed function at the borrowed `x`. It must write **every** gradient entry, including mathematical zeros. The solver copies `start`, borrows its own point buffer for each call and pre-fills the distinct gradient buffer with NaN before each actual invocation. Neither slice may be retained; `x` must not be mutated. Treat positive and negative zero as the same mathematical coordinate for value and derivative; rounded endpoint equality uses numeric comparisons.

An objective may use `clear(gradient)` followed by complete accumulation, provided every coordinate is mathematically accounted for. Do not simply clear an omitted derivative to satisfy the interface. Poll the supplied context inside expensive caller loops. The solver does not recover callback panics or enforce immutability of external data. A callback with mutable or random data violates the fixed-objective contract; a finite but incorrect derivative is not automatically detected by poisoning.

If the callback returns an error, `errors.Is` must see `ErrObjective`, the callback cause and any observed simultaneous `ctx.Err()`. If the callback returns nil, cancellation precedes output validation. A nonfinite value or any unwritten/nonfinite gradient coordinate matches both `ErrObjective` and `ErrNaNInf`. A failed callback is never retried with a different step.

### Result and nilability

| Field / method | Meaning after successful `Minimize` |
| --- | --- |
| `Value` | Finite value at the published accepted point, not the last rejected probe |
| `GradientInf` | Maximum absolute coordinate of the associated full gradient, at most tolerance |
| `LastStep` | Last accepted positive multiplier; 0 at stationary start |
| `Iterations` | Committed steps, not callback attempts |
| `Evaluations` | Actual objective invocations, including the initial call |
| `SkippedPairs` | Accepted steps with nonpositive rounded curvature; no ring change |
| `Point()` | Independent length-d coordinate copy |
| `Gradient()` | Independent length-d gradient copy |
| `IsNil()` | Pointer presence only; structurally implements `core.Nilable` without an import |

`(*Result)(nil).IsNil()` is true; `(&Result{}).IsNil()` is false, but both uninitialized receivers reject vector access with `ErrNilResult`. Any failed solve returns `nil, err`; never publish an incumbent or last candidate as success. The two private vectors are immutable after publication and do not retain the curvature workspace. Public scalar diagnostics can be modified by the caller; synchronize concurrent writes. Independent solves own independent workspaces. Shared callbacks and data must themselves be safe for concurrent use. A previously fitted point may be used as a fresh start, but no history transfers.

<a id="lbfgs-history"></a>

## 4. Inverse-Hessian approximation and bounded history

For a committed point $x_k$, gradient $g_k$ and a strong-Wolfe candidate $x_{k+1}$, form the differences of the **actual rounded endpoints**, not the algebraic displacement $a p$:

$$
s_k=x_{k+1}-x_k,\qquad y_k=g_{k+1}-g_k,\qquad \rho_k=1/(s_k^T y_k).
$$

In exact arithmetic the BFGS inverse update is

$$
H^+=(I-\rho s y^T)H(I-\rho y s^T)+\rho s s^T.
$$

![Inverse BFGS update](https://latex.codecogs.com/svg.image?H%5E%2B%3D%28I-%5Crho%20sy%5ET%29H%28I-%5Crho%20ys%5ET%29%2B%5Crho%20ss%5ET)

The limited-memory algorithm applies the retained updates to a gradient without allocating $H$. It starts from an identity scale, or the scale of the newest retained pair:

$$
\gamma=1\quad(h=0),\qquad\gamma=\frac{s_{\rm new}^Ty_{\rm new}}{y_{\rm new}^Ty_{\rm new}}\quad(h>0).
$$

```text
q = g
for j = newest ... oldest:
    alpha[j] = rho[j] * dot(s[j], q)
    q = q - alpha[j] * y[j]
r = gamma * q
for j = oldest ... newest:
    beta = rho[j] * dot(y[j], r)
    r = r + s[j] * (alpha[j] - beta)
p = -r
d0 = dot(g, p)                 # strict sign policy; must be negative
```

The pair store uses two flat `m*d` arrays, `rho[m]`, `alpha[m]`, a head index and count. Logical age and physical slot differ after wrap; both passes index `alpha` by the corresponding physical slot.

```text
capacity=3             slot 0   slot 1   slot 2   oldest
insert P1, P2, P3        P1       P2       P3       0
insert P4                P4       P2       P3       1
insert P5                P4       P5       P3       2
skip nonpositive pair    P4       P5       P3       2
pass 1: P5 -> P4 -> P3     pass 2: P3 -> P4 -> P5
```

If rounded `s^T y <= 0`, increment `SkippedPairs` and keep every retained pair, scalar, head and scale unchanged. Otherwise check `y^T y`, `rho` and `gamma` before storing the pair; both scales must be finite and strictly positive. Evict the oldest slot only at full capacity. A representability failure is `ErrNumeric`, even if the candidate already meets the gradient tolerance. A computed nonnegative descent derivative is `ErrDescent`, not a hidden history reset.

For a genuine exact-arithmetic descent direction and strong curvature, the ideal secant curvature is positive: $s^Ty=a(d(a)-d_0)\ge a(1-C_2)(-d_0)>0$. The implementation uses actual rounded displacements and checked reductions, so this algebra is not a license to skip the curvature checks.

<a id="lbfgs-search"></a>

## 5. Strong Wolfe state machine

Fix the committed origin $x$, direction $p$, and $d_0=g^Tp<0$ for one search. Define $\phi(a)=f(x+ap)$ and $d(a)=\nabla f(x+ap)^Tp$. Both conditions include equality:

$$
\phi(a)\le\phi(0)+C_1 a d_0,\qquad |d(a)|\le-C_2 d_0.
$$

![Strong Wolfe conditions](https://latex.codecogs.com/svg.image?%5Cphi%28a%29%5Cle%5Cphi%280%29%2BC_1ad_0%2C%5Cquad%7Cd%28a%29%7C%5Cle-C_2d_0)

The solver checks sufficient decrease first. Trial coordinates are represented in binary64 and the actual returned objective/gradient, not a model prediction, drive acceptance.

| State / predicate | Transition | Committed state |
| --- | --- | --- |
| Initial evaluation | Success if gradient norm <= tolerance; else allocate history | Start only |
| Nonstationary, iteration gate | Direction or `ErrIterations` | Unchanged |
| Direction | Strict negative derivative or `ErrDescent`/`ErrNumeric` | Unchanged |
| Bracket start | `previous=origin`, `a=1` | Unchanged |
| Candidate admission | poll; global evaluation gate; local trial gate; construct finite distinct rounded point | Unchanged |
| Bracket: failed Armijo or nondecrease vs previous after first trial | `zoom(lo=previous, hi=trial)` | Unchanged |
| Bracket: both Wolfe conditions pass | provisional acceptance | Unchanged until correction check |
| Bracket: curvature fails and derivative >= 0 | `zoom(lo=trial, hi=previous)` | Unchanged |
| Bracket: still descending too steeply | double, capped by `MaxStep`; no growth -> `ErrLineSearch` | Unchanged |
| Zoom | `a=lo+(hi-lo)/2`; endpoint equality -> `ErrLineSearch` | Unchanged |
| Zoom: failed Armijo or `phi(a)>=phi(lo)` | replace `hi` with trial | Unchanged |
| Zoom: both Wolfe conditions pass | provisional acceptance | Unchanged until correction check |
| Zoom: curvature fails, derivative and `hi-lo` have same sign (or derivative zero) | retain old `lo` as `hi`, then trial becomes `lo` | Unchanged |
| Zoom: otherwise | trial becomes `lo` | Unchanged |
| Accepted trial | form actual differences, skip or store pair, commit point and counters | New accepted point |
| Commit | norm test before next iteration gate; poll before publication | New accepted point or nil on failure |

`lo` and `hi` are **roles**, not sorted endpoints. The reversed bracket is legal. Compare signs directly instead of multiplying derivative by interval span. The endpoint stores step, objective, gradient norm and complete gradient together. Reconstruct rounded coordinates with the same affine arithmetic; matching an evaluated endpoint reuses its data. Each admitted candidate spends a trial, but reuse spends no callback. The implemented global evaluation gate precedes the local trial gate even before cache equality is established. A candidate equal to the committed origin is `ErrLineSearch`, not a successful small step.

### Manual trace: one-dimensional zoom

For $f(x)=2x^2$, $x_0=1$, $p=-4$, $d_0=-16$, $C_1=10^{-4}$ and $C_2=0.1$, the curvature bound is 1.6. The initial value is 2.

| Actual evaluation | a | x | f(x) | d(a), mathematical reference | Action |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 1 | 2 | -16 | initial |
| 2 | 1 | -3 | 18 | 48 | fail decrease; enter zoom |
| 3 | 0.5 | -1 | 2 | 16 | fail decrease; replace hi |
| 4 | 0.25 | 0 | 0 | 0 | pass both; validate pair; commit |

The implementation need not compute a trial directional derivative when Armijo already fails. This trace gives `Iterations=1`, `Evaluations=4`, `LastStep=0.25`, `Value=0`. `TestZoom` anchors the trace. For $f(x)=-x$, derivative remains constant along descent and cannot satisfy strong curvature; step-cap exhaustion is a failure, not a successful move.

<a id="lbfgs-numeric"></a>

## 6. Numerical range, rounding and failure

Ordinary scalar products use rounded binary64 products and increasing coordinate order with Neumaier compensated addition. With running sum `S`, compensation `c`, product `v` and `t=RN(S+v)`, update `c` by `(S-t)+v` when `abs(S)>=abs(v)`, otherwise by `(v-t)+S`, with binary64 operation boundaries; finalize with `RN(S+c)`. Compensation reduces summation error but does not eliminate product rounding, certify the exact sign of every nonzero result or guarantee a correctly rounded dot.

Restart the **whole** dot from the original binary64 operands in `math/big.Rat` when a product overflows, a nonzero product rounds to zero, either accumulator/final sum becomes nonfinite, or a strict reduction with nonzero products gives a zero. Round the exact rational result once to nearest, ties-to-even. Strict reductions reject a nonzero exact value rounded to zero; ordinary rounded curvature and recursion terms can be zero. Exact fallback is not an arbitrary-precision optimizer: all stored vectors and scales remain binary64.

For `[1e308, 1e308, 1] dot [2, -2, 1]`, the first two binary64 products would overflow, but the exact represented products cancel and the final value is 1. Rejecting the first infinite intermediate or continuing from an already-rounded partial accumulator is wrong.

`base+a*b` and `base+C1*a*d0` use explicitly rounded ordinary multiply/add stages, with whole-expression rational fallback on range loss. The Armijo factor order is `C1*a`, then `*d0`, then `+base`. An always-fused FMA would change the ordinary rounding contract. Scalar recursion products and accepted coordinate differences must have finite computed values; ordinary scaled coordinates may round to zero. Positive history quotients must stay finite and positive. The curvature comparison threshold itself is a rounded product; it may be zero. No universal epsilon, saturation, or zero-to-default replacement is used.

### Error map and actionable diagnosis

Classify with `errors.Is`, not message text. All 13 package sentinels:

| Sentinel | Stage and meaning | Action |
| --- | --- | --- |
| `ErrNilContext` | Missing context interface | Supply a valid active context |
| `ErrNilObjective` | Missing callback | Supply a fixed analytic objective |
| `ErrBadShape` | Empty start | Build a positive-dimensional parameter vector |
| `ErrInvalidPlan` | Invalid budget, coefficient, tolerance or cap | Validate all eight explicit fields |
| `ErrResource` | Dimension or native-int workspace gate | Reduce d or m; check resource model |
| `ErrNaNInf` | Nonfinite start, or invalid callback output together with `ErrObjective` | Inspect data and every derivative |
| `ErrObjective` | Callback returned error or failed output validation | Inspect joined cause; no step retry |
| `ErrNumeric` | Required arithmetic/scale not representable | Audit physical units, magnitude and gradient math |
| `ErrDescent` | Computed nonnegative descent derivative | Audit conditioning and gradient consistency; do not silently restart |
| `ErrLineSearch` | No acceptable representable step under search rules, cap or trials | Inspect Wolfe inequalities, gradient and explicit search limits |
| `ErrEvaluations` | Global callback gate exhausted | Reconsider callback budget and objective cost |
| `ErrIterations` | Nonstationary after accepted-step budget | Reassess conditioning, stopping scale and iteration budget |
| `ErrNilResult` | Access to nil/uninitialized result vector | Check returned error; never consume invalid artifact |

The original context cause can be returned without a package sentinel, or joined with `ErrObjective` if the callback itself fails. In a long scan, observed cancellation wins at the polling boundary. No partial result is usable after any failure.

<a id="lbfgs-resources"></a>

## 7. Counters, memory and complexity

For a solver-produced, unmodified successful result, let $k$ be `Iterations`, $E$ be `Evaluations`, and $s$ be `SkippedPairs`:

$$
0\le s\le k\le\mathrm{MaxIterations},\quad
1+k\le E\le\min(\mathrm{MaxEvaluations},1+k\,\mathrm{MaxTrials}),\quad h=\min(m,k-s).
$$

The initial evaluation is included. Each step starts a new local candidate count; failed candidates and cached endpoints do not increment iterations. The accepted point and its norm are committed after correction admission, then tested for convergence before the next iteration gate. An initially stationary start can succeed with `MaxEvaluations=1`, `Iterations=0`, `Evaluations=1`, `LastStep=0`. The result's counters exclude later caller-side validation calls.

| Payload | float64 elements |
| --- | ---: |
| S, Y rings | $2md$ |
| rho, alpha | $2m$ |
| Current point/gradient, direction, trial point/gradient, two endpoint gradient caches | $7d$ |
| Admitted conservative working-vector allowance | $8d$ |

Endpoint gradient cache arrays are reused for accepted differences after search completes. Ordinary nonstationary vector payload is $8((2m+7)d+2m)$ bytes; admission reserves

$$
B=8((2m+8)d+2m)\le\mathrm{MaxInt}.
$$

At $d=65536,m=64$, the conservative limit is 71,304,192 B; the ordinary allocated vector payload is 70,779,904 B. The check uses native `int`, reserves $2m$ scalar slots and compares $d$ to $\lfloor(\lfloor\mathrm{MaxInt}/8\rfloor-2m)/(2m+8)\rfloor$ before multiplying by dimension. No signed-to-unsigned conversion is required. Stationary admission retains only two d-vectors plus the result. The budget excludes the caller's input and callback workspace, runtime metadata, later accessor copies and temporary exact arithmetic. It is not a process RSS limit.

With retained count $h_k\le m$, trial count $T_k$ and callback costs $F_j$, ordinary total time is $O(d+md+\sum_k(1+h_k+T_k)d+\sum_{j=1}^{E}F_j)$; the $md$ allocation/zeroing and step sum are absent for an initially stationary point. Space is $O(md)$ before publication, $O(d)$ retained; each accessor copies in $O(d)$ time and space. A fallback dot requires $O(d)$ variable-precision rational operations with bounded binary64 product exponent/significand ranges and up to $O(\log d)$ additional sum bits; its allocation/time profile is separate. There is no dense $d^2$ inverse matrix. Context polling bounds coordinate work, not wall-clock latency inside a callback or a rational operation.

<a id="lbfgs-examples"></a>

## 8. Executable use and engineering workflows

A complete minimal law example (the independent target is the exact minimizer):

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/optim/lbfgs"
)

func main() {
    // A fixed identity-Hessian calibration residual in two coordinates.
    target := [2]float64{2, -1}
    fn := func(ctx context.Context, x, g []float64) (float64, error) {
        if err := ctx.Err(); err != nil {
            return 0, err
        }
        var f float64
        for i := range target {
            g[i] = x[i] - target[i] // Write every derivative at this x.
            f += 0.5 * g[i] * g[i]
        }
        return f, nil
    }
    plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001,
        MaxTrials: 40, GradInfTol: 1e-8, C1: 1e-4, C2: 0.9, MaxStep: 64}
    r, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, fn, plan)
    if err != nil {
        fmt.Println(err)
        return
    }
    point, err := r.Point()
    if err != nil {
        fmt.Println(err)
        return
    }
    fmt.Printf("point=%v iterations=%d evaluations=%d step=%g\n",
        point, r.Iterations, r.Evaluations, r.LastStep)
    // Output: point=[2 -1] iterations=1 evaluations=2 step=1
}
```

The complete scenario suite lives in [example_test.go](../optim/lbfgs/example_test.go). These are engineered offline data, not industrial measurements or validation of field deployment.

| `ExampleMinimize_` suffix | Engineering question | Observable evidence |
| --- | --- | --- |
| `sensorArrayCalibration` | Fit offset/gain across 12 channels | 48 train, 12 holdout readings; max error 1.290 -> 0.012 C |
| `regularizedPowerModel` | Compare explicit L2 penalties | Report coefficient norms and independent RMSE; stronger shrinkage need not improve prediction |
| `scaledActuatorFit` | Compare physical and scaled parameter bases | Same physical fit; 45 vs 7 evaluations for the fixture, checked physical gradient |
| `stationaryWarmStart` | Verify a saved reference offset | One evaluation, no history, no committed step |
| `missingGradientFailsClosed` | Missing derivative on a reused gradient buffer | Joined objective/nonfinite errors and nil result |
| `pumpMaintenanceTriage` | Smooth Bernoulli loss for inspection prioritization | 16 train/8 holdout; Brier vs training-rate baseline; caller-owned threshold |
| `thermalRelaxation` | Fit positive amplitude/time constant via log coordinates | 12 train/4 holdout; 3.645 -> 0.015 C RMSE; independent physical screening |

### Nonlinear thermal relaxation and the gradient chain rule

After shutdown, model the enclosure temperature at time $t$ by $T(t)=T_{\rm ambient}+A\exp(-t/\tau)$, with $A>0,\tau>0$. The fixture uses independently fixed ambient 20 C, amplitude reference $A_0=20$ C and time reference $\tau_0=10$ min. Let $A=A_0 e^{z_0}$ and $\tau=\tau_0 e^{z_1}$. The solver sees unconstrained dimensionless $z$, not a clipped physical trial.

$$
r_i=\frac{T(t_i)-T_i}{A_0},\quad f(z)=\frac1{2n}\sum_i r_i^2,
\quad g_0=\frac1n\sum_i r_i\frac{A e^{-t_i/\tau}}{A_0},
\quad g_1=\frac1n\sum_i r_i\frac{A e^{-t_i/\tau}}{A_0}\frac{t_i}{\tau}.
$$

The log-coordinate gradient and the physical-coordinate gradient are different quantities. Validate the transformed model's finite positive parameters; an out-of-range exponential is a callback failure, not a hidden bound constraint. For an independent reference at a fixed $\tau$, solve the scalar linear coefficient exactly in real arithmetic as $A(\tau)=\sum_i e_i(T_i-T_{\rm ambient})/\sum_i e_i^2$, $e_i=\exp(-t_i/\tau)$, then minimize the one-dimensional residual profile on a separately chosen interval for this fixture. That oracle gives approximately 23.99844 C and 18.03052 min, independent of the two-loop recursion.

Run the canonical example:

```sh
go test ./optim/lbfgs -run '^ExampleMinimize_thermalRelaxation$' -count=1 -v
go test ./optim/lbfgs -run '^Example' -count=20
go test -race ./optim/lbfgs -run '^Example' -count=1
```

Its deterministic stdout is specified in the source:

```text
train=12 holdout=4 ambient=20.0 C
amplitude=23.998 C time-constant=18.031 min
holdout RMSE before=3.645 C after=0.015 C
stationary=true screen=true
```

The holdout threshold is an illustrative predeclared 0.15 C, not an equipment safety specification. Do not transfer the example's tolerance, coefficients or acceptance threshold into a real control system without a model and uncertainty review.

<a id="lbfgs-composition"></a>

## 9. Independent regression comparison and model integration

```text
Frozen training rows + targets + explicit lambda
                 |
          numeric/matrix
                 |
         +-------+--------+
         |                |
 ridge.FitThroughOrigin   caller Objective -> lbfgs.Minimize
         |                |
         +-------+--------+
                 |
 Independent normal equations / coefficients / gradient residual
                 |
     Caller-owned heldout validation and model identity
```

These are caller-side artifact routes. `lbfgs` has no internal graph, matrix, ridge or econometrics dependency. [`examples/optimizer_regression.go`](../examples/optimizer_regression.go) uses a shared 12-by-3 design and a strictly positive penalty. It compares the same physical no-intercept, uncentered objective in ridge and LBFGS:

$$
F(w)=\frac{\|Xw-y\|_2^2}{2n}+\frac{\lambda}{2}\|w\|_2^2,\qquad
\nabla F(w)=\frac{X^T(Xw-y)}{n}+\lambda w.
$$

![Origin-constrained regularized objective](https://latex.codecogs.com/svg.image?F%28w%29%3D%5Cfrac%7B%5C%7CXw-y%5C%7C_2%5E2%7D%7B2n%7D%2B%5Cfrac%7B%5Clambda%7D%7B2%7D%5C%7Cw%5C%7C_2%5E2)

The independent witness solves $(X^TX/n+\lambda I)w=X^Ty/n$ for this small well-conditioned fixture; it is not a proposed production replacement for the QR solver. Changing intercept, scaling, denominator or regularization basis would invalidate the comparison. The executable checks coefficient differences, independently evaluated residuals and objective agreement before printing PASS. Use `go run ./examples/verify.go -only optimizer_regression -repeat -race` on the complete checkout; direct file execution is `go run ./examples/optimizer_regression.go`.

For a future caller implementing a smooth Bernoulli model, use a fixed training cohort, stable `log1p`/softplus and sigmoid computations, a full analytic gradient, and explicitly owned intercept penalty policy. `lbfgs` itself has no logistic fit or prediction API. Compare a Newton and limited-memory solver on identical loss, penalty, normalization, coordinate basis, initial point and stopping scale. Record coefficient/gradient residual, heldout loss, callback count, elapsed time and memory. An iteration count is not a performance comparison when objective and Hessian costs differ. The optimizer never proves chronology, calibration or business safety; preserve feature availability and matured labels with the owning evaluation packages.

<a id="lbfgs-verification"></a>

## 10. Verification and release discipline

External tests use `package lbfgs_test`. The history oracle reconstructs the dense inverse BFGS updates from accepted pairs and compares directions after wrap; the search oracle verifies accepted Wolfe conditions independently of production helpers. `TestWideDot`, `TestRoundedEndpointReuse`, `TestPartialWrite`, `TestGammaUnderflowAfterWolfe`, `TestWorkspaceAdmissionSignedHistory`, `TestMaximumWorkspaceNonstationary`, `TestZeroGradientAtBudget` and the deterministic cancellation tests protect separate failure boundaries. `TestLogCoordinateThermalModel` checks two explicit parameter bases against a closed-form physical reference derived from two observations, and verifies an out-of-training-time prediction. Use exact bits for signed-zero/representable law tests and independently justified residual tolerances for approximate solves.

```sh
gofmt -l optim/lbfgs
go test -count=1 ./optim/lbfgs
go test -race ./optim/lbfgs
go vet ./optim/lbfgs
golangci-lint run ./optim/lbfgs/...
go test -coverprofile=/tmp/lbfgs.cover ./optim/lbfgs
go tool cover -func=/tmp/lbfgs.cover
go test ./optim/lbfgs -run '^$' -bench . -benchmem
go run ./examples/verify.go -only optimizer_regression -repeat -race
```

Read the [UES](lvlath_UES.md) coverage rule: at least 92% weighted statements for the package **and every instrumented production file**, without rounding up. Files without instrumentable statements are N/A. Measure the full profile, not an average of printed function percentages. Benchmarks distinguish history-intensive full solves, diagonal full solves, stationary admission and exact range fallback; external benchmark calls do not isolate the private two-loop kernel. Record d, m, evaluation count, ns/op, B/op, allocs/op, Go version, architecture and GOMAXPROCS. Do not infer a speedup from fewer callbacks alone. A package test pass is not a full-repository CI pass.

### Source and mathematical references

- Liu and Nocedal, *On the limited memory BFGS method for large scale optimization* (1989), [paper](https://users.iems.northwestern.edu/~nocedal/PDFfiles/limited-memory.pdf).
- Nocedal and Wright, *Numerical Optimization*, second edition, Chapters 3 and 7: Wolfe search and limited-memory quasi-Newton methods. The package fixes its own deterministic bisection, rounding, budget and failure policy; these are not a claim to reproduce every textbook variant.
- [Package implementation](../optim/lbfgs/), [tutorial](TUTORIAL.md#lbfgs-foundations), [FAQ](FAQ_%26_TIPS.md#lbfgs-faq), [composition maps](PACKAGE_COMPOSITION.md#3-numeric--machine-learning), [engineering standard](lvlath_UES.md).
