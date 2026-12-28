// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs implements deterministic limited-memory BFGS unconstrained
// minimization with a strong Wolfe bracket and oriented bisection line search.
// It owns the numerical search, not the statistical or physical objective.
//
// # Domain and applicability
//
// Minimize accepts a positive-dimensional finite binary64 vector, an Objective
// returning a scalar value and its complete analytic gradient, and an explicit
// Plan. The callback must represent one fixed differentiable function throughout
// the solve. Smooth nonlinear calibration and regularized model losses are
// natural applications. For ordinary or L2-regularized linear least squares,
// prefer the specialized ml/ols or ml/ridge solver when its objective matches.
//
// Success means the computed gradient infinity norm is at most GradInfTol;
// this is stationarity in the caller's parameter coordinates, not a proof of
// local or global minimality, model quality, or safety of deploying a parameter.
// Bound constraints, nonsmooth L1 penalties, finite differences, stochastic
// batches, preprocessing, parallel evaluations and cross-run history are not
// supported. Reparameterization requires a corresponding gradient chain rule.
//
// # Explicit policy and admission
//
// Plan is a value: all eight fields are mandatory, and its zero value is invalid.
// Admission checks context presence, current cancellation, callback presence,
// dimension (1..65536), Plan, finite start values in index order, and checked
// workspace size, before the first allocation or objective invocation. History
// is 1..64, MaxIterations 1..1000000, MaxEvaluations 1..10000000, MaxTrials
// 1..256; GradInfTol is positive and finite, 0<C1<C2<1, and 1<=MaxStep<=2^30.
// No implicit defaults, restarts or relaxed tolerances are applied.
//
// # Objective, ownership and cancellation
//
// The start is copied. Each callback receives distinct temporary point and
// gradient buffers, with every gradient entry prefilled with NaN. The callback
// must read but never mutate or retain x, write every gradient entry (including
// zero), and neither retain the gradient nor change the objective's dataset.
// Treat both signs of zero as the same mathematical coordinate; endpoint reuse
// compares numerical coordinates, not their bit encodings. A finite but
// incorrect analytic derivative is still a caller contract violation.
// Cancellation is cooperative: check ctx inside an expensive callback. The
// solver polls at stage boundaries and at most every 1024 coordinates in long
// scans, including exact reductions. It does not recover callback panics.
// A nil context is rejected; custom context implementations must obey the Go
// context contract, including safe methods on the supplied interface value.
//
// A callback error preserves ErrObjective, the original cause and any observed
// concurrent cancellation through errors.Is. After a nil callback error,
// cancellation precedes finite-output checks; a nonfinite value or gradient
// matches both ErrObjective and ErrNaNInf. No callback failure is retried.
// Every error returns a nil Result, including numeric and budget exhaustion.
//
// # Numerical and state-transition laws
//
// Direction construction traverses retained (s,y) pairs newest to oldest, then
// oldest to newest. Empty history uses gamma=1; the newest retained pair fixes
// gamma=(s^T y)/(y^T y). Nonpositive rounded s^T y increments SkippedPairs
// without modifying the ring; positive curvature must admit finite positive rho
// and gamma before insertion. The oldest slot is evicted only at capacity.
//
// Finite inputs include subnormals and either sign of zero. Dot products use
// index-order Neumaier summation of rounded binary64 products, with exact
// rational recomputation on intermediate overflow or a lost nonzero product.
// A strict zero from nonzero products is also checked exactly. The fallback
// rounds once to nearest, ties-to-even; ordinary dots are compensated, not
// guaranteed correctly rounded. Trial coordinates, recursion affine updates
// and Armijo bounds use checked ordinary operations with the same range fallback.
// Unrepresentable required arithmetic or positive scales yield ErrNumeric;
// a computed nonnegative descent derivative yields ErrDescent.
//
// Bracket starts at one, doubles up to MaxStep, then zoom bisects oriented
// endpoints without sorting. Armijo and strong curvature include equality.
// Saved rounded endpoints reuse their callback data, but each admitted candidate
// spends a trial. The global evaluation gate precedes the local trial gate,
// even before a candidate is identified as a cached endpoint.
// A trial identical to the origin, exhausted step cap or indistinguishable
// midpoint is ErrLineSearch. A rejected trial never increments Iterations.
//
// # Result, resources and determinism
//
// Evaluations counts actual invocations, including the initial one. Iterations
// counts committed steps only. SkippedPairs is bounded by Iterations. A successful
// run has 1+Iterations <= Evaluations <= min(MaxEvaluations, 1+Iterations*MaxTrials).
// The initial point may succeed with one evaluation, zero iterations and LastStep=0;
// after a committed step the gradient test precedes the next iteration gate.
// Independent calls own independent workspace. IsNil reports pointer presence,
// not initialization; Point and Gradient reject nil/zero results and return
// independent copies. Public scalar fields are caller-mutable; synchronize
// concurrent writes yourself. Read-only results can be shared safely.
//
// For dimension d and capacity m, vector payload is at most
// 8*((2*m+8)*d+2*m) bytes; this implementation uses seven working vectors plus
// two m*d rings and two length-m scalar arrays on the nonstationary path.
// Admission reserves fixed scalar slots and divides the int element limit by
// the vector count before any dimension-dependent multiplication. The largest
// admitted payload is 71304192 bytes, representable even on 32-bit Go.
// A stationary start allocates only its two coordinate vectors and result.
// Callback/input memory, later accessor copies, runtime overhead and exact
// rational scratch are excluded. Ordinary work per step is O((m+trials)*d)
// plus callback work. Exact fallback uses variable-precision operations, not
// constant-time float operations. No dense d-by-d inverse Hessian is allocated.
// Coordinate order, ring order and line-search transitions are fixed; identical
// inputs and deterministic callback behavior on the same numerical environment
// produce repeatable results. There is no hard real-time cancellation guarantee.
//
// # AI-Hints
//
// Do not sort zoom endpoints, reverse either history pass independently, skip
// gradient poisoning, accept Armijo alone, replace explicit Plan fields, or
// publish a rejected trial. A smaller loss change is not the stopping test.
// Use a fixed training snapshot, stable analytic loss, and an independent
// application-level validation set; do not interpret stationarity as accuracy.
// Compare specialized regression and general optimization only on the same loss,
// penalty basis and coordinate system. The nonlinear thermal example shows how
// caller-owned log coordinates require a corresponding analytic chain rule.
package lbfgs
