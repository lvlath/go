// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs defines the objective, explicit policy, and detached result.
// This file owns caller-visible state, field semantics and pointer nilability.
package lbfgs

import "context"

// Objective evaluates a fixed differentiable function and its full gradient.
// Both outputs must describe exactly the supplied point in the same coordinates.
//
// Implementation:
//   - Stage 1: the solver fills every gradient coordinate with NaN.
//   - Stage 2: the caller computes the value and writes every analytic derivative.
//   - Stage 3: the solver validates the complete output and its infinity norm.
//
// Behavior highlights:
//   - The point and gradient have independent storage and equal positive lengths.
//   - A finite value with an unwritten gradient is an objective failure, not success.
//
// Inputs:
//   - ctx: active cooperative cancellation context for this evaluation.
//   - x: borrowed read-only finite coordinates; neither mutate nor retain the slice.
//   - gradient: borrowed writable buffer; write every entry, including exact zeros.
//
// Returns:
//   - float64: the finite scalar objective at x.
//   - error: nil on success; a caller-defined failure otherwise.
//
// Errors:
//   - Callback errors retain ErrObjective and the original cause; concurrent cancellation is joined.
//   - Nonfinite value or gradient returns ErrObjective together with ErrNaNInf.
//
// Determinism:
//   - The same point must yield the same value and gradient for a fixed objective.
//   - Numerically equal coordinates, including either sign of zero, describe the same point;
//     endpoint reuse does not distinguish zero bit encodings.
//     Do not encode distinct model states in signed zero.
//
// Complexity:
//   - Caller-defined objective cost, plus O(d) solver validation and O(1) extra scratch on success.
//
// Notes:
//   - The solver does not recover callback panics or support changing datasets between evaluations.
//   - Independent Minimize calls may overlap; the caller owns synchronization of any shared callback data.
//   - Cancel long data scans inside Objective; the solver cannot interrupt code that does not cooperate.
//
// AI-Hints:
//   - Do not differentiate another point, retain borrowed buffers, or omit zero-valued derivatives.
//   - For a reparameterized model, transform the gradient by the same coordinate chain rule.
type Objective func(ctx context.Context, x, gradient []float64) (float64, error)

// Plan fixes the complete resource and numerical policy of one solve.
// The value is copied without inference or implicit completion of any field.
//
// Implementation:
//   - Stage 1: check every budget and finite threshold before allocating workspace.
//   - Stage 2: use the policy unchanged for recurrence, line search and stopping.
//   - Stage 3: report actual accepted iterations and callback invocations in Result.
//
// Behavior highlights:
//   - All fields are mandatory, including History and the two Wolfe coefficients.
//   - One evaluation is a legal budget for an initially stationary point.
//
// Inputs:
//   - Supply the complete policy explicitly, in the parameter basis used by Objective.
//
// Returns:
//   - Value-only configuration with no mutable slice or callback aliases.
//
// Errors:
//   - ErrInvalidPlan: any field or relation outside its documented domain.
//
// Determinism:
//   - A given Plan fixes the search cap, candidate gates, stopping rule and ring capacity.
//
// Complexity:
//   - Time O(1), Space O(1) for policy validation and copying.
//
// Notes:
//   - The zero Plan is invalid. Gradient tolerance depends on the user's units and scaling.
//
// AI-Hints:
//   - Do not use a tolerance chosen in normalized coordinates unchanged in physical coordinates.
//   - Do not confuse accepted steps, candidates and actual callback invocations.
type Plan struct {
	// History is the maximum number of retained curvature pairs.
	// Its domain is 1 through 64, inclusive; workspace grows linearly with this capacity.
	// This is a maximum, not a requirement that the first iterations fill the ring.
	History int

	// MaxIterations limits accepted steps, excluding the initial point.
	// Its domain is 1 through 1,000,000, inclusive; convergence wins after the final allowed step.
	MaxIterations int

	// MaxEvaluations limits callback invocations, including the initial evaluation.
	// Its domain is 1 through 10,000,000, inclusive; it precedes the local candidate gate.
	// One evaluation is sufficient only when the initial point already satisfies GradInfTol.
	MaxEvaluations int

	// MaxTrials limits bracket and zoom candidates together for each accepted-step search.
	// Its domain is 1 through 256, inclusive; rounded endpoint reuse spends a candidate, not a callback.
	MaxTrials int

	// GradInfTol is the inclusive maximum absolute coordinate of the accepted gradient.
	// It must be finite and strictly positive, in the units of the objective's parameter derivatives.
	GradInfTol float64

	// C1 is the sufficient-decrease coefficient in the Armijo inequality.
	// It is dimensionless and must satisfy 0 < C1 < C2.
	C1 float64

	// C2 is the strong curvature coefficient for the trial directional derivative.
	// It is dimensionless and must satisfy C1 < C2 < 1.
	C2 float64

	// MaxStep caps positive bracket expansion from the initial unit trial.
	// It is a finite dimensionless step multiplier in [1, 2^30].
	MaxStep float64
}

// Result describes a successful stationary point and its search diagnostics.
// Its private vectors are detached from the caller and immutable after publication.
//
// Implementation:
//   - Stage 1: retain only successfully accepted points and validated gradients.
//   - Stage 2: on convergence, transfer the two committed vectors into the result.
//   - Stage 3: expose independent copies through Point and Gradient.
//
// Behavior highlights:
//   - No partial result is returned on failure; all diagnostics describe one committed state.
//   - Initially stationary results have Iterations=0, Evaluations=1 and LastStep=0.
//
// Inputs:
//   - Construct through Minimize; the zero value is an uninitialized artifact.
//
// Returns:
//   - Point and Gradient return independent length-d slices; IsNil tests pointer presence only.
//
// Errors:
//   - ErrNilResult for vector access on nil or zero-value receivers.
//
// Determinism:
//   - Coordinate order is unchanged; counters follow the actual accepted-step and callback order.
//
// Complexity:
//   - O(d) retained vector storage; O(d) time and space per vector copy; O(1) IsNil.
//
// Notes:
//   - Public scalar diagnostics are caller-mutable; concurrent writes require caller synchronization.
//   - Private result vectors cannot be mutated by accessor callers or subsequent solves.
//
// AI-Hints:
//   - Value is the last accepted objective, not the last attempted value.
//   - A finite non-nil Result alone does not certify a global or even local minimum.
type Result struct {
	// Value is the objective at the published point.
	// It is finite and comes from the successful evaluation associated with Point and Gradient.
	Value float64

	// GradientInf is the largest absolute coordinate of the published gradient.
	// It is finite, nonnegative and does not exceed the requested GradInfTol.
	GradientInf float64

	// LastStep is the most recently accepted positive line-search multiplier.
	// It is zero only when the initial point satisfies the stopping criterion.
	LastStep float64

	// Iterations counts committed line-search steps.
	// The initial point does not increment it, and a rejected trial is not an iteration.
	Iterations int

	// Evaluations counts actual Objective invocations, including the initial call.
	// Cached endpoint data consume no additional callback budget.
	Evaluations int

	// SkippedPairs counts accepted steps with nonpositive rounded displacement curvature.
	// Such steps leave the existing history and its gamma scale unchanged.
	// This counter is not a count of failed probes or failed objective evaluations.
	SkippedPairs int

	point    []float64 // Detached accepted coordinates; never exposed by alias.
	gradient []float64 // Validated gradient of exactly point; never exposed by alias.
}

// IsNil reports whether the receiver is a nil Result pointer.
// It structurally implements the library's Nilable interface without a graph dependency.
//
// Implementation:
//   - Compare the receiver directly with nil; never dereference it.
//
// Behavior highlights:
//   - A typed-nil pointer held in an interface returns true; &Result{} returns false.
//
// Inputs:
//   - r: any *Result, including nil.
//
// Returns:
//   - bool: true exactly when the pointer is nil.
//
// Determinism:
//   - Depends only on pointer presence, not on any mutable diagnostic field.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - No error or allocation is possible. Pointer presence is not result validity.
//
// AI-Hints:
//   - Use Point or Gradient to check initialization; never turn IsNil into a convergence test.
func (r *Result) IsNil() bool {
	return r == nil // Match the shared pointer-presence convention, including typed nil.
}
