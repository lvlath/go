// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs exposes the canonical minimization facade and detached result accessors.
// This file separates public admission from the numerical kernel and owns vector access.
package lbfgs

import "context"

// Minimize solves a smooth unconstrained problem using limited-memory BFGS.
// Success means the computed gradient infinity norm is within plan.GradInfTol.
//
// Implementation:
//   - Stage 1: validate context, objective, dimension, plan, input values and workspace size, in that order.
//   - Stage 2: copy the start, evaluate the full gradient, and iterate two-loop/strong Wolfe steps.
//   - Stage 3: commit each accepted pair and publish only after convergence and a final cancellation check.
//
// Behavior highlights:
//   - The initial evaluation counts; an initially stationary point needs no line search or history.
//   - Both Wolfe conditions are inclusive. A nonpositive rounded curvature pair is skipped without eviction.
//   - There are no implicit defaults, restarts, numerical differentiation or partial results.
//   - A previously fitted point is an admissible start, but curvature history is never transferred.
//   - MaxTrials counts candidates, including cached endpoints; Evaluations counts only actual calls.
//   - The global evaluation gate precedes the local trial gate, even before cache matching.
//   - A Wolfe-accepted trial is provisional until its correction pair is admitted.
//
// Inputs:
//   - ctx: non-nil active context; cancellation is cooperative, including within Objective.
//   - start: finite, caller-owned coordinates, dimension 1..65536, borrowed read-only during the call.
//   - fn: fixed differentiable objective supplying the complete gradient of exactly the borrowed point.
//   - plan: explicit, fully populated value policy; no field is inferred or modified.
//     History controls the memory/recursion tradeoff; GradInfTol is in the supplied gradient basis.
//     MaxIterations and MaxEvaluations bound distinct events; MaxTrials and MaxStep bound each search.
//     C1 and C2 govern sufficient decrease and strong curvature, not the convergence threshold.
//
// Returns:
//   - *Result: detached accepted point, full gradient and counters on success.
//   - error: nil on success; every failure returns a nil Result.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrNilObjective, ErrBadShape/ErrResource, ErrInvalidPlan,
//     ErrNaNInf, ErrResource: admission precedence, from context through workspace sizing.
//   - ErrObjective: callback error or nonfinite output; underlying causes, including cancellation, are preserved.
//   - ErrNumeric: unrepresentable arithmetic, including required nonzero sign or positive scaling.
//   - ErrDescent, ErrLineSearch: nonnegative search derivative or inability to accept a representable step.
//   - ErrEvaluations, ErrIterations: global callback and accepted-step budgets, respectively.
//   - ctx.Err(): cancellation before publication; callback failures preserve this cause when present.
//
// Determinism:
//   - Coordinate-order reductions; newest-first then oldest-first recursion; bracket doubling and oriented zoom.
//   - The same finite inputs, explicit policy and deterministic callback produce the same observable execution.
//
// Complexity:
//   - Ordinary Time O(d + m*d + sum((h+1+trials)*d + callback work)), d=len(start),
//     m=History, h=current retained pair count; the m*d initialization is bypassed at stationarity.
//   - Space O(md); vector payload <= 8*((2*m+8)*d+2*m) bytes, excluding callback and exact rational scratch.
//   - Exact fallback has variable-precision arithmetic cost; it is not a constant-time float operation.
//
// Notes:
//   - Independent solves share no mutable workspace. Caller mutation of start or callback data is unsupported.
//   - A stationary point may be a saddle. No global or local minimum certificate is implied.
//   - A finite-difference or stochastic callback is not an equivalent substitute for the required
//     fixed analytic gradient. A caller may explicitly reparameterize the objective and start.
//
// AI-Hints:
//   - Do not substitute a small step or loss change for the gradient stop criterion.
//   - Do not publish a rejected trial or change the training sample during a solve.
//   - Set every Plan field explicitly; the common profile in examples is not a library default.
//   - On budget exhaustion, keep the last externally validated model; there is no partial Result.
//   - For a linear least-squares objective, first compare with the dedicated QR-based solver.
func Minimize(ctx context.Context, start []float64, fn Objective, plan Plan) (*Result, error) {
	// Establish the entire public contract before allocating or invoking user code.
	if err := validate(ctx, start, fn, plan); err != nil {
		return nil, err // Preserve the exact admission class and cancellation cause.
	}
	// Delegate the numerical work to the single canonical kernel.
	return minimize(ctx, start, fn, plan)
}

// Point returns a deep copy of the accepted coordinates in the supplied parameter basis.
// Mutating the returned slice cannot change this Result or any later copy.
//
// Implementation:
//   - Stage 1: require an initialized receiver, including a nonempty point.
//   - Stage 2: allocate and copy the private vector in coordinate order.
//   - Stage 3: transfer ownership of the independent slice to the caller.
//
// Behavior highlights:
//   - The zero Result has no point; a real all-zero solution still has a positive dimension.
//
// Inputs:
//   - r: successful Result; nil and zero-value receivers are admitted as errors.
//
// Returns:
//   - []float64: caller-owned length-d copy, or nil on error.
//
// Errors:
//   - ErrNilResult: nil or uninitialized receiver.
//
// Determinism:
//   - Original coordinate order, preserving binary64 values.
//
// Complexity:
//   - Time O(d), Space O(d), including the detached copy.
//
// Notes:
//   - Concurrent read-only access is safe; copying an exported scalar is not synchronization.
//
// AI-Hints:
//   - Do not use IsNil as an initialization check; handle the error returned here.
func (r *Result) Point() ([]float64, error) {
	// Distinguish an absent/uninitialized result from a valid zero coordinate vector.
	if r.IsNil() || len(r.point) == 0 {
		return nil, ErrNilResult
	}
	// Allocate a new backing array so the caller cannot corrupt the accepted point.
	return append([]float64(nil), r.point...), nil
}

// Gradient returns a deep copy of the full gradient at the accepted point.
// Its coordinates use the objective's original parameter basis.
//
// Implementation:
//   - Stage 1: require an initialized receiver, including a nonempty gradient.
//   - Stage 2: copy the entire private gradient into independent storage.
//   - Stage 3: return the caller-owned vector without recomputing Objective.
//
// Behavior highlights:
//   - No callback is invoked and no evaluation budget is consumed by this accessor.
//
// Inputs:
//   - r: successful Result; nil and zero-value receivers return an error.
//
// Returns:
//   - []float64: caller-owned length-d copy in the objective's coordinate basis.
//
// Errors:
//   - ErrNilResult: nil or uninitialized receiver.
//
// Determinism:
//   - Original coordinate order; repeated reads return independent equal values.
//
// Complexity:
//   - Time O(d), Space O(d), including the detached copy.
//
// Notes:
//   - The gradient corresponds to Point and Value, not an intervening line-search probe.
//
// AI-Hints:
//   - Inspect this vector to diagnose coordinate-scale effects; do not replace the stop criterion by its mean.
func (r *Result) Gradient() ([]float64, error) {
	// Guard nil and empty artifacts before reading their private backing storage.
	if r.IsNil() || len(r.gradient) == 0 {
		return nil, ErrNilResult
	}
	// Return an independent gradient snapshot, not a mutable view of the result.
	return append([]float64(nil), r.gradient...), nil
}
