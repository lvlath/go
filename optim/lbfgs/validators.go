// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs validates the public domain before allocating solver storage.
// Admission order is independent of numerical work and user callback behavior.
package lbfgs

import (
	"context"
	"math"
)

const (
	maxDimension   = 65536      // Largest admitted coordinate vector.
	maxHistory     = 64         // Largest retained correction ring.
	maxIterations  = 1_000_000  // Maximum accepted steps per solve.
	maxEvaluations = 10_000_000 // Maximum callback attempts, including the start.
	maxTrials      = 256        // Shared bracket/zoom candidate budget per step.
	maxStep        = 1 << 30    // Upper bound on the dimensionless step multiplier.
	pollStride     = 1024       // Maximum coordinate interval between cancellation polls.
	pairVectors    = 2          // S and Y ring vectors per slot; also rho and alpha scalars.
	workVectors    = 8          // Conservative allowance for all dimension-sized work vectors.
	floatBytes     = 8          // Payload bytes per binary64 coordinate.
)

// poll checks cancellation at the beginning of a scan and at fixed coordinate intervals.
// The caller owns stage-boundary polls; this helper bounds long-loop work between them.
//
// Implementation:
//   - Stage 1: identify the start of each fixed-size coordinate block.
//   - Stage 2: query the context only on those boundaries; preserve its error unchanged.
//
// Behavior highlights:
//   - Index zero is always a polling point, including vectors shorter than pollStride.
//
// Inputs:
//   - ctx: non-nil context admitted by validate; i: nonnegative zero-based index.
//
// Returns:
//   - Observed ctx.Err() or nil; nil between boundaries is not a fresh context observation.
//
// Determinism:
//   - Poll at 0, pollStride, 2*pollStride, and so on, independently of coordinate values.
//
// Complexity:
//   - Time O(1), Space O(1), excluding caller-defined context behavior.
//
// AI-Hints:
//   - Retain explicit stage-boundary checks around Objective and publication; a short
//     scan may otherwise finish without observing cancellation after index zero.
func poll(ctx context.Context, i int) error {
	// Index zero always polls, even when the whole vector is shorter than a stride.
	if i%pollStride == 0 {
		return ctx.Err()
	}
	return nil
}

// validate admits inputs in the documented precedence before any heavy allocation.
// It never invokes the objective or changes caller-owned data.
//
// Implementation:
//   - Stage 1: validate context and callback presence, then dimension and complete Plan.
//   - Stage 2: scan every initial coordinate in order, polling cancellation.
//   - Stage 3: prove the complete vector payload fits int before allocation and poll again.
//
// Behavior highlights:
//   - The workspace check uses the same signed integer domain as slice lengths and offsets.
//   - No data or parameter is normalized; zero signs and finite subnormals remain admissible.
//
// Inputs:
//   - ctx: caller context; start: borrowed initial vector; fn: fixed analytic objective.
//   - p: explicit value-copy policy, including the history capacity and all search budgets.
//
// Returns:
//   - nil only after all stages succeed, otherwise the first applicable failure.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrNilObjective, ErrBadShape/ErrResource,
//     ErrInvalidPlan, ErrNaNInf, ErrResource, ctx.Err(), in admission order.
//
// Determinism:
//   - Shape precedes Plan; Plan precedes the left-to-right finite-value scan; sizing follows it.
//
// Complexity:
//   - Time O(d), Space O(1), d=len(start); no solver vector or ring is allocated here.
//
// AI-Hints:
//   - Do not convert arbitrary signed Plan fields to unsigned sizes or move the
//     workspace check before Plan/value validation; the error precedence is observable.
func validate(ctx context.Context, start []float64, fn Objective, p Plan) error {
	// Stage 1: establish a usable callback boundary before inspecting other inputs.
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if fn == nil {
		return ErrNilObjective
	}
	// Stage 2: reject impossible or oversized dimensions before plan/value scans.
	d := len(start)
	if d == 0 {
		return ErrBadShape
	}
	if d > maxDimension {
		return ErrResource
	}
	// Stage 3: validate the complete explicit policy, never a defaulted substitute.
	if err := validatePlan(p); err != nil {
		return err
	}
	// Stage 4: admit finite binary64 values, including subnormals and either zero sign.
	for i, v := range start {
		if err := poll(ctx, i); err != nil {
			return err
		}
		if !finite(v) {
			return ErrNaNInf
		}
	}
	// Stage 5: all lengths use int, the same domain as make, len and slice offsets.
	// The admitted History bounds pairSlots to 128 and perCoordinate to 136.
	pairSlots := pairVectors * p.History // S/Y vectors per coordinate; rho/alpha scalar slots.
	perCoordinate := pairSlots + workVectors
	// Reserve the fixed rho/alpha slots before admitting the dimension-dependent payload.
	// Solve (perCoordinate*d + pairSlots)*floatBytes <= MaxInt for d using division
	// BEFORE multiplication. The denominator is positive; the subtraction is safe
	// because even on 32-bit Go the element limit is much larger than pairSlots.
	maxElements := math.MaxInt / floatBytes
	if d > (maxElements-pairSlots)/perCoordinate {
		return ErrResource
	}
	// Do not enter allocation or user code after observed cancellation.
	return ctx.Err()
}

// validatePlan checks all budget and numeric relations on a value-copy policy.
// No budget is optional; one evaluation is sufficient only for a stationary start.
//
// Implementation:
//   - Stage 1: enforce positive bounded integer budgets before they can drive allocations.
//   - Stage 2: reject nonfinite floating-point parameters explicitly.
//   - Stage 3: enforce the tolerance, ordered Wolfe coefficients and step cap.
//
// Inputs:
//   - p: original caller policy copied by value; no field is inferred.
//
// Returns:
//   - nil only if every field and cross-field relation is admitted.
//
// Errors:
//   - ErrInvalidPlan for any out-of-domain field or coefficient relation.
//
// Determinism:
//   - Integer domains first, finite thresholds second, then numerical relations.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Do not normalize or clamp the policy; every budget is a caller contract.
//   - Keep the History check before all arithmetic involving its value.
func validatePlan(p Plan) error {
	// Budget limits constrain allocation and counters independently of convergence.
	if p.History < 1 || p.History > maxHistory || p.MaxIterations < 1 || p.MaxIterations > maxIterations ||
		p.MaxEvaluations < 1 || p.MaxEvaluations > maxEvaluations || p.MaxTrials < 1 || p.MaxTrials > maxTrials {
		return ErrInvalidPlan
	}
	// Reject NaN explicitly: ordinary relational comparisons would admit it.
	if !finite(p.GradInfTol) || !finite(p.C1) || !finite(p.C2) || !finite(p.MaxStep) {
		return ErrInvalidPlan
	}
	// The line search starts at one and requires strictly ordered Wolfe coefficients.
	if p.GradInfTol <= 0 || p.C1 <= 0 || p.C1 >= p.C2 || p.C2 >= 1 || p.MaxStep < 1 || p.MaxStep > maxStep {
		return ErrInvalidPlan
	}
	return nil
}
