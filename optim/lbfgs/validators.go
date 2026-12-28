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
// Inputs: active ctx and nonnegative zero-based index. Returns: ctx.Err() or nil.
// Complexity: O(1) time and space, excluding caller-defined context behavior.
func poll(ctx context.Context, i int) error {
	// Index zero always polls, even when the whole vector is shorter than a stride.
	if i%pollStride == 0 {
		return ctx.Err()
	}
	return nil
}

// validate admits inputs in the documented precedence before any heavy allocation.
// It never invokes the objective or changes caller-owned data.
// Implementation: context/function, dimension, plan, finite coordinates, then workspace bytes.
// Errors: ErrNilContext, cancellation, ErrNilObjective, ErrBadShape, ErrResource,
// ErrInvalidPlan, ErrNaNInf; the first failing stage wins.
// Determinism: left-to-right coordinate scan. Complexity: O(d) time, O(1) space.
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
	// Stage 5: domain limits prove that these uint64 products cannot overflow uint64.
	// Checking total payload against int also proves each individual offset fits int.
	elements := (pairVectors*uint64(p.History)+workVectors)*uint64(d) + pairVectors*uint64(p.History)
	if elements > uint64(math.MaxInt)/floatBytes {
		return ErrResource
	}
	// Do not enter allocation or user code after observed cancellation.
	return ctx.Err()
}

// validatePlan checks all budget and numeric relations on a value-copy policy.
// No budget is optional; one evaluation is sufficient only for a stationary start.
// Errors: ErrInvalidPlan for any out-of-domain field. Complexity: O(1) time and space.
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
