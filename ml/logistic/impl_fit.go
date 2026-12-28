// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic integrates the fixed statistical objective with limited-memory BFGS.
// This file owns initialization, the solver boundary and independent publication checks.
package logistic

import (
	"context"
	"errors"
	"math"

	"github.com/lvlath/go/optim/lbfgs"
)

const (
	solverHistory     = 8    // Retained correction-pair capacity.
	solverIterations  = 200  // Maximum accepted steps.
	solverEvaluations = 2001 // Maximum actual callbacks including the initial point.
	solverTrials      = 40   // Maximum candidates per line search.
	gradTol           = 1e-8 // Inclusive gradient infinity-norm threshold in input coordinates.
	solverC1          = 1e-4 // Armijo sufficient-decrease coefficient.
	solverC2          = 0.9  // Strong Wolfe curvature coefficient.
	solverMaxStep     = 64   // Maximum line-search multiplier.
)

// fit trains the admitted data using the fixed smooth optimization profile.
// It retains no caller input after returning and does not expose any unverified point.
// Implementation:
//   - Allocate the zero slopes, analytical intercept and reusable callback scratch.
//   - Solve with the real L-BFGS engine and preserve its full error chain.
//   - Verify the accepted objective and gradient independently; compute training diagnostics.
//   - Check cancellation and transfer exclusive ownership of the detached coefficients to Model.
//
// Behavior highlights: only the fixed solver profile is used, with no fallback solution.
// Inputs: validated d and p, positive count k, active context.
// Returns: verified diagnostics and detached model, or nil and the original error classification.
// Errors: ErrSolver preserves lower-level causes; verification and diagnostics retain their own errors.
// Determinism: analytical start, fixed solver policy, ordered reductions and final row scan.
// Complexity: O(E*n*d+I*m*d+n*d) ordinary time and O((m+1)*d) ordinary workspace;
// line-search vector work is bounded by the fixed candidate budget. Wide arithmetic is extra.
// AI-Hints: do not count independent verification as a solver callback or use a partially accepted point.
func fit(ctx context.Context, d Data, p Plan, k int) (*FitResult, error) {
	// The admitted class counts and explicit prior guarantee positive logarithm arguments.
	w := make([]float64, d.Cols+1)
	w[0] = math.Log(float64(k)+p.BalancedPriorMass/2) - math.Log(float64(d.Rows-k)+p.BalancedPriorMass/2)
	// Reuse one accumulator vector across the serial callbacks and independent verification.
	ev := evaluator{data: d, plan: p, grad: make([]accumulator, len(w))}
	result, err := lbfgs.Minimize(ctx, w, ev.evaluate, lbfgs.Plan{
		History: solverHistory, MaxIterations: solverIterations, MaxEvaluations: solverEvaluations,
		MaxTrials: solverTrials, GradInfTol: gradTol, C1: solverC1, C2: solverC2, MaxStep: solverMaxStep,
	})
	if err != nil {
		return nil, errors.Join(ErrSolver, err)
	}
	// Point and Gradient are detached copies supplied by the solver's result accessors.
	w, pointErr := result.Point()
	old, gradientErr := result.Gradient()
	// These accessors are independent; preserve both causes if the solver artifact is invalid.
	if err := errors.Join(pointErr, gradientErr); err != nil {
		return nil, errors.Join(ErrSolver, err)
	}
	// The solver counters are frozen; this verification call never enters Minimize.
	f, norm, err := verifySolution(ctx, &ev, w, old, result.Value, result.GradientInf)
	if err != nil {
		return nil, err
	}
	out := &FitResult{
		Objective: f, GradientInf: norm, Iterations: result.Iterations, Evaluations: result.Evaluations,
		Rows: d.Rows, Positives: k, SingleClass: k == 0 || k == d.Rows,
		StrictlySeparatedAtFit: k > 0 && k < d.Rows,
	}
	if err := diagnose(ctx, d, w, out); err != nil {
		return nil, err
	}
	// Commit only after every diagnostic and final context check has succeeded.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out.Model = &Model{weights: w}
	return out, nil
}

// verifySolution repeats the complete evaluation at the detached accepted point.
// Numeric equality is required for the objective and every derivative, including the infinity norm.
// Implementation: use fresh gradient storage, rerun the canonical evaluator and compare each coordinate.
// Inputs: detached accepted w and old gradient, reported objective and gradient norm.
// Returns: independently evaluated objective and infinity norm, both finite on success.
// Errors: original evaluation error, cancellation or ErrNumeric on disagreement or excess norm.
// Determinism: compare coordinates in their original order, using numeric equality.
// Notes: this does not call the solver or change its counters.
// AI-Hints: the recomputed norm alone cannot certify agreement of the entire gradient.
// Complexity: O(n*d) ordinary time, O(d) extra gradient copy; wide replay is unchanged.
func verifySolution(ctx context.Context, ev *evaluator, w, old []float64, value, reportedNorm float64) (float64, float64, error) {
	g := make([]float64, len(w))
	f, err := ev.evaluate(ctx, w, g)
	if err != nil {
		return 0, 0, err
	}
	// A length mismatch clears same before the loop, so short-circuiting prevents invalid indexing.
	// Check the complete accepted artifact as a unit, rather than publishing a partial verification.
	same := f == value && len(g) == len(old)
	norm := 0.0
	for j, v := range g {
		if err := poll(ctx, j); err != nil {
			return 0, 0, err
		}
		same = same && v == old[j]
		norm = math.Max(norm, math.Abs(v))
	}
	if !same || norm > gradTol || norm != reportedNorm {
		return 0, 0, ErrNumeric
	}
	return f, norm, nil
}

// diagnose computes strict training margins and maximum absolute logit at the verified point.
// A single-class sample remains non-separated by definition; a zero margin also clears the flag.
// Determinism: original row order; no probability rounding participates in the margin test.
// Errors: ctx.Err() or ErrNumeric from the shared predictor.
// Complexity: O(n*d) ordinary time, O(1) ordinary scratch.
func diagnose(ctx context.Context, d Data, w []float64, out *FitResult) error {
	for i, y := range d.Y {
		z, err := logit(ctx, w, d.X[i*d.Cols:(i+1)*d.Cols])
		if err != nil {
			return err
		}
		out.MaxAbsLogit = math.Max(out.MaxAbsLogit, math.Abs(z))
		// Compare signs directly; rounded probabilities cannot establish a strict margin.
		if (y == 1 && z <= 0) || (y == 0 && z >= 0) {
			out.StrictlySeparatedAtFit = false
		}
	}
	return nil
}
