<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/KALMAN.md
  Package reference: github.com/lvlath/go/econometrics/kalman
  Purpose: causal linear state-space filtering with explicit missing channels.
  Contract status: first-release implementation; numerical acceptance is revision-specific.
  Scope: one transition, compressed innovations, Joseph covariance, immutable states.
  License: AGPL-3.0-only. See ../LICENSE.
-->
# Kalman: causal discrete state-space estimation

`econometrics/kalman` advances an already initialized posterior by one model index.
It is equally applicable to slowly varying regression coefficients, localization,
and sensor fusion. The caller owns physical units, elapsed time, model parameters,
source readiness and external decision policy. It is not a fitted model or smoother.

## Equations and assumptions

The process and observation disturbances have zero mean, are mutually uncorrelated
(and uncorrelated with the prior error under the model), and have caller-supplied
covariances. Conditional-moment interpretation requires the linear Gaussian model;
more generally this is a linear minimum mean-square estimator under the appropriate
second-moment assumptions. The process factor may be rank deficient.

$$
x^- = F x + \mathrm{Shift},\qquad P^-=(FP)F^T+GG^T.
$$

For the ascending observed channel indices, select the corresponding rows of H,
entries of Z and the principal submatrix of R. Do not condition on the missing
channel or replace its variance by an artificial large number.

$$
v=Z_o-H_o x^-,\qquad U=P^-H_o^T,\qquad S=H_oU+R_o.
$$

Solve the one multi-RHS system $SK^T=U^T$ using the matrix Cholesky factor. Do not
form an inverse. The returned condition estimate is the dependency's measured
one-norm condition diagnostic; strictly greater than `MaxCondition1` rejects.

$$
x^+=x^-+Kv,\qquad A=I-KH_o,\qquad P^+=(AP^-)A^T+(KR_o)K^T.
$$

![Joseph covariance update](https://latex.codecogs.com/svg.image?P%5E%2B%3D%28I-KH_o%29P%5E-%28I-KH_o%29%5ET%2BK%20R_o%20K%5ET)

The Joseph form limits subtractive cancellation but does not guarantee that
finite-precision output remains SPD. Admission therefore checks the initial P,
full R, P^-, S and P^+ with `matrix.FactorCholesky(ctx, m, 0, 0)`. A failed
covariance is an error; no diagonal jitter or automatic reset is performed.

## Public contract

| Symbol | Role |
|---|---|
| `Start(ctx, Initial)` | Admit and detach a posterior at any int64 index. |
| `StartScalar(ctx, index, mean, variance)` | Same initialization for d=1; variance is P, not a standard deviation. |
| `Step(ctx, previous, Frame)` | Predict, optionally update, publish `*Result` with prior, posterior and diagnostics. |
| `StepScalar(ctx, previous, ScalarFrame)` | Explicit 1-state, 1-channel adaptation to `Step`; no alternative solver. |
| `Advance(ctx, previous, Frame)` | Same canonical computation; return only the posterior. |
| `State.Snapshot()` | Detached mean/covariance/index for an external checkpoint. |
| `Result` | Canonical result type, same identity and methods under either spelling. |
| `Result.Prior()` / `Posterior()` | Immutable state pointers at the new index. |
| `Initial.IsNil()`, `State.IsNil()`, `Result.IsNil()` | Pointer nilness only, not mathematical validity. |

`d=len(Mean)` is 1 through 64, `p=len(Z)` is 1 through 32; matrices use
full row-major storage. All fields are mandatory, even on a prediction-only frame.

| Frame field | Shape | Units / interpretation |
|---|---|---|
| F | d × d | state transition, output-state/input-state units |
| Shift | d | deterministic displacement in state units |
| NoiseFactor | d × d | G, with GG^T in state-pair covariance units |
| H | p × d | observation/state units |
| R | p × p | full measurement-pair covariance |
| Z, Valid | p each | finite measurement and independent readiness |

With k observed channels, `Observed` has k ascending original indices,
`Innovation` has k entries, `InnovationCovariance` k × k and `Gain` d × k.
When k=0 all four slices are nil, Updated=false, Condition1=0; the prior and
posterior are equal in content. With k>0 Updated=true even for zero innovation
or gain. A true zero measurement is not missing. All masked placeholders must
still be finite. Negative and positive zero compare equal for input symmetry. The scalar facade
uses the same named fields as Frame with scalar values instead of slices. Its
zero value is not a valid model. `Advance` does not skip innovation diagnostics
or reduce the cost of the canonical computation; it discards them on return.

### Small complete example: a missing measurement and a measured zero

The first frame has a gain-independent transition; the next frame observes zero
with an identity transition. Values are in one physical state unit and its square.

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/econometrics/kalman"
)

func run() error {
    ctx := context.Background()
    state, err := kalman.StartScalar(ctx, -1, 1, 0.5)
    if err != nil {
        return err
    }
    frames := []kalman.ScalarFrame{
        {Index: 0, F: 2, Shift: -1, NoiseFactor: 1, H: 1, R: 1, Z: 999, Valid: false},
        {Index: 1, F: 1, Shift: 0, NoiseFactor: 0, H: 1, R: 1, Z: 0, Valid: true},
    }
    for _, frame := range frames {
        result, err := kalman.StepScalar(ctx, state, frame)
        if err != nil {
            return err // Preserve the previous committed state.
        }
        next, err := result.Posterior()
        if err != nil {
            return err
        }
        cp, err := next.Snapshot()
        if err != nil {
            return err
        }
        fmt.Printf("index=%d updated=%t x=%.2f P=%.2f\n", cp.Index, result.Updated, cp.Mean[0], cp.Covariance[0])
        state = next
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
index=0 updated=false x=1.00 P=3.00
index=1 updated=true x=0.25 P=0.75
```

For multiple correlated channels, use `Frame` and `Step` together. Do not split
one correlated observation into independent scalar corrections.

## Ownership, sequence and failures

```text
 State(i) -> full Frame admission -> prediction -> Prior(i+1)
                                      |
                                k == 0?  yes -> Posterior = Prior
                                      |
                                      no
                                      v
                     compress -> matrix solve -> Joseph -> Posterior(i+1)
```

The caller's slices must be stable during a call. State storage is not exported;
Snapshot allocates detached copies, and result diagnostic arrays belong to the
caller. Independent calls may share an admitted read-only State. Do not overwrite
an exported State value through its pointer while another call reads it.

Check errors with `errors.Is`. The precedence is nil context, already-cancelled
context, missing state, contiguous sequence (including MaxInt64 rejection),
dimensions and lengths, numeric inputs, full covariance, prior, innovation,
condition threshold, posterior and publication. Start allows any int64. No
partial result is returned. Matrix roots and range causes are retained. Context
must be a valid non-nil context implementation, not a typed-nil implementation.

| Error | Origin / action |
|---|---|
| `ErrNilContext`, context errors | Context admission or cancellation; retry with a new active context if appropriate. |
| `ErrNilState` | Step or Snapshot has a nil or uninitialized state; initialize explicitly. |
| `ErrSequence` | Duplicate, skipped or overflowing index; retain the committed state. |
| `ErrBadShape`, `ErrResource` | Invalid dimensions/lengths or exceeded bounded profile. |
| `ErrNaNInf` | A source input is nonfinite, even if its channel is masked. |
| `ErrNumeric` | A required arithmetic boundary is unrepresentable, or MATRIX reports `ErrOverflow`. |
| `ErrCovariance` | Initial P, full R, predicted P or posterior P fails MATRIX admission. |
| `ErrInnovation` | v, U, S or gain solution cannot be admitted; preserve the matrix/context cause. |
| `ErrCondition` | A successfully returned innovation estimate exceeds `MaxCondition1`; equality is allowed. |
| `ErrNilResult` | Prior/Posterior called on a nil or uninitialized result; IsNil alone is not a readiness test. |

`matrix.ErrAsymmetry`, `matrix.ErrNotPositiveDefinite` and `matrix.ErrOverflow`
are retained when returned by the dependency. Do not classify using error text.
`ErrCovariance` does not necessarily mean mathematical indefiniteness: finite
factorization and condition calculation may reject an extreme SPD matrix.

## Numerical range and memory

Ordinary products use ascending-index Neumaier accumulation. The private FP,
A, AP and KR matrices retain expression provenance. If any term overflows or a
nonzero product rounds to zero, the affected published compound cell is replayed
using exact `math/big.Rat` operands, with one nearest-even binary64 rounding at
that publication boundary. Nonfinite required outputs fail with `ErrNumeric`;
finite subnormals are legal subject to the dependency's SPD and range checks.
The ordinary path is compensated, not an exact arithmetic guarantee. Covariances
and S calculate the lower triangle before bitwise mirroring the upper triangle.

Ordinary time is O(d³+p³+d²k+dk²+k³), including full R admission and condition
work in matrix. Own float64 storage is O(d²+p²+dk), bounded conservatively by
24d²+12p²+16dp+8(d+p) elements. The conservative own live bound is
6d²+2p²+4dp+3d+2p elements (previous state included); at d=64, p=32 this
is 35,072 float64s, or 280,576 bytes, versus the ceiling of 144,128 float64s
(1,153,024 bytes). At most p native indices are accounted separately. The
maximum byte count including 64-bit indices is 1,153,280, representable on
both 32-bit and 64-bit Go; the checked native-int byte admission follows
already bounded dimensions without sign-changing integer conversion.
Intermediate caches are lazy and separately
bounded by 3d²+dk rational cells, with bounded expression depth; their integer
limb allocation and matrix's own work are not part of that float64 budget.
Cancellation is polled during ordinary and rational work, before/after calls to
matrix, and before publication. No hard real-time or total RSS guarantee is made.

The existing matrix implementation normalizes its factorization and measures
condition even for a covariance-only admission. Extreme dynamic ranges may be
rejected by that dependency; this is not a Kalman-specific relaxation of SPD.

## Runnable use cases

Run all five package examples with:

```sh
go test ./econometrics/kalman -run '^ExampleStep_' -count=1
```

The examples demonstrate changing beta, a localization blackout, correlated
cooling-loop sensors, external checkpoint restoration and covariance quarantine.
They contain explicit engineered data and deterministic complete output. The
beta example reports common matured-pair RMS versus a frozen coefficient and
an exposure turnover/cost proxy. Navigation reports withheld fixes and high
variance. The cooling-loop example runs a separate diagonal-R counterfactual,
not a fallback. Checkpoint recovery checks source identity and offset; covariance
quarantine verifies bitwise state preservation before retrying the same index.

The composite `examples/causal_beta.go` combines the frozen origin-constrained
`ml/ols` baseline, the causal Kalman candidate and aligned `evaluation/pairedloss`
diagnostics. It also checks an independent scalar recurrence and computes RMS,
regime-specific errors and hedge turnover on explicit common rows.

```sh
go run examples/causal_beta.go
go run ./examples/verify.go -only causal_beta -repeat -race
```

## AI-Hints / operational pitfalls

- Update beta(t) only after the synchronized BTC(t) and XRP(t) observations
  are both available. A future BTC(t+1) may enter the residual calculation
  after maturity, never the earlier beta update. Missing synchronized data
  propagates uncertainty and must not authorize a trading decision.
- Preserve the full R validation even when all channels are missing. Do not
  substitute a large measurement variance, hidden regularization, or diagonal
  jitter for masking, covariance admission or condition rejection.
- Persist the math version, filter ID, state units, clock/session, source
  revision/offset, parameter checksum and frame index in an application-owned
  authenticated envelope around Snapshot. Verify them before Start. Retry an
  unchanged rejected index; never advance the committed pointer on error.
- A smaller residual RMS or MAE does not authorize a trading action or establish
  predictive value, independence, or net economic benefit. Turnover and costs
  require independent evaluation; exposure surveillance is not fill simulation.
- No automatic Q/R calibration, RTS smoothing, EKF/UKF, outlier gating, history
  storage or policy decisions are part of this package.
