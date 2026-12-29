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
| `Step(ctx, previous, Frame)` | Predict, optionally update, publish prior, posterior and diagnostics. |
| `Advance(ctx, previous, Frame)` | Same canonical computation; return only the posterior. |
| `State.Snapshot()` | Detached mean/covariance/index for an external checkpoint. |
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
still be finite. Negative and positive zero compare equal for input symmetry.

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
24d²+12p²+16dp+8(d+p) elements. Intermediate caches are lazy and separately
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
They contain explicit engineered data and deterministic complete output.

The composite `examples/causal_beta.go` combines the frozen origin-constrained
`ml/ols` baseline, the causal Kalman candidate and aligned `evaluation/pairedloss`
diagnostics. It also checks an independent scalar recurrence and computes RMS,
regime-specific errors and hedge turnover on explicit common rows.

```sh
go run examples/causal_beta.go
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
