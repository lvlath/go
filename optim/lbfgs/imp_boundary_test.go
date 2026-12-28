// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test verifies numerical and publication boundaries through Minimize.
// The smooth objectives below are independent of the private history implementation.
package lbfgs_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

// TestGammaUnderflowAfterWolfe isolates scale admission from line-search success.
// The first step satisfies both conditions, but the positive inverse scale is
// smaller than half the smallest subnormal and must not become a zero scale.
func TestGammaUnderflowAfterWolfe(t *testing.T) {
	const epsilon = 1e-150
	const coupling = 1e300
	plan := profile()
	plan.GradInfTol = math.SmallestNonzeroFloat64
	// f(x,y)=x^2/2-epsilon*x+coupling*x*y is smooth, with an exact analytic gradient.
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = x[0] - epsilon + coupling*x[1]
		g[1] = coupling * x[0]
		return x[0]*x[0]/2 - epsilon*x[0] + coupling*x[0]*x[1], nil
	}
	var trace []observation
	result, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, record(fn, &trace), plan)
	failure(t, result, err, lbfgs.ErrNumeric)
	// The initial and unit trial values suffice. A rejected Wolfe trial would probe again.
	mustEqualInt(t, len(trace), 2, "accepted trial before gamma failure")
	vector(t, trace[1].x, []float64{epsilon, 0}, 0)
	// Independent analytic bounds: sy is about 1e-300, yy about 1e300;
	// rho is representable, whereas sy/yy is about 1e-600.
	sy := trace[1].x[0] * (trace[1].g[0] - trace[0].g[0])
	yy := trace[1].g[1] * trace[1].g[1]
	if !(sy > 0 && yy > 0 && !math.IsInf(1/sy, 0) && sy/yy == 0) {
		t.Fatal("invalid independent scale-range witness")
	}
}

// TestStationarySaddleIsNotMinimum verifies that the stopping law is not a
// curvature certificate. The same function has arbitrarily lower nearby values.
func TestStationarySaddleIsNotMinimum(t *testing.T) {
	plan := profile()
	plan.MaxEvaluations = 1
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0], g[1] = 2*x[0], -2*x[1]
		return x[0]*x[0] - x[1]*x[1], nil
	}
	result, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, fn, plan)
	x, g := point(t, result, err)
	vector(t, x, []float64{0, 0}, 0)
	vector(t, g, []float64{0, 0}, 0)
	mustEqualInt(t, result.Iterations, 0, "stationary iterations")
	mustEqualInt(t, result.Evaluations, 1, "stationary evaluations")
	near(t, result.LastStep, 0, 0)
	// The independent nearby value is lower even though the published norm is zero.
	if f, e := fn(context.Background(), []float64{0, .125}, make([]float64, 2)); e != nil || f >= result.Value {
		t.Fatalf("expected strict decrease away from saddle: value=%g err=%v", f, e)
	}
}

// TestMaximumWorkspaceNonstationary exercises the actual largest admitted ring,
// not just the stationary shortcut. An identity Hessian needs exactly one step.
func TestMaximumWorkspaceNonstationary(t *testing.T) {
	const dimension = 65536
	const capacity = 64
	start := make([]float64, dimension)
	target := make([]float64, dimension)
	for i := range target {
		target[i] = float64(i%3 - 1)
	}
	plan := profile()
	plan.History, plan.MaxIterations, plan.MaxEvaluations, plan.MaxTrials = capacity, 1, 2, 1
	result, err := lbfgs.Minimize(context.Background(), start, identity(target), plan)
	x, g := point(t, result, err)
	vector(t, x, target, 0)
	vector(t, g, start, 0)
	for i, v := range start {
		if v != 0 {
			t.Fatalf("start[%d] mutated to %g", i, v)
		}
	}
	mustEqualInt(t, result.Iterations, 1, "maximum workspace iterations")
	mustEqualInt(t, result.Evaluations, 2, "maximum workspace evaluations")
	mustEqualInt(t, result.SkippedPairs, 0, "maximum workspace skipped pairs")
}

// TestWorkspaceAdmissionSignedHistory rejects invalid capacities before any
// allocation derived from them. It also anchors dimension/Plan/value precedence
// on the same int domain used by slice lengths on 32-bit and 64-bit Go.
func TestWorkspaceAdmissionSignedHistory(t *testing.T) {
	const maxDimension = 65536
	const maxHistory = 64
	ctx := context.Background()
	// This callback deliberately cannot succeed: all cases must fail admission.
	calls := 0
	fn := func(_ context.Context, _, _ []float64) (float64, error) {
		calls++
		return 0, nil
	}
	// A poisoned coordinate distinguishes plan validation from the later value scan.
	start := []float64{math.NaN()}
	for _, history := range []int{math.MinInt, -1, 0, maxHistory + 1, math.MaxInt} {
		plan := profile()
		plan.History = history
		result, err := lbfgs.Minimize(ctx, start, fn, plan)
		failure(t, result, err, lbfgs.ErrInvalidPlan)
	}
	// An admitted capacity does not hide a nonfinite start coordinate.
	for _, history := range []int{1, maxHistory} {
		plan := profile()
		plan.History = history
		result, err := lbfgs.Minimize(ctx, start, fn, plan)
		failure(t, result, err, lbfgs.ErrNaNInf)
	}
	// Shape and dimension checks must win even over an extreme invalid Plan.
	plan := profile()
	plan.History = math.MinInt
	result, err := lbfgs.Minimize(ctx, nil, fn, plan)
	failure(t, result, err, lbfgs.ErrBadShape)
	result, err = lbfgs.Minimize(ctx, make([]float64, maxDimension+1), fn, plan)
	failure(t, result, err, lbfgs.ErrResource)
	mustEqualInt(t, calls, 0, "callbacks before workspace admission")
}

// TestWorkspaceAdmissionExtremes checks both dimension and History endpoints.
// Stationarity makes even the largest valid admission cheap while the separate
// nonstationary test above exercises the actual maximum-capacity allocation.
func TestWorkspaceAdmissionExtremes(t *testing.T) {
	const maxDimension = 65536
	const maxHistory = 64
	ctx := context.Background()
	for _, dimension := range []int{1, maxDimension} {
		for _, history := range []int{1, maxHistory} {
			plan := profile()
			plan.History, plan.MaxEvaluations = history, 1
			start := make([]float64, dimension)
			// Admit subnormal and signed-zero coordinates without changing their bits.
			start[0] = math.Copysign(0, -1)
			if dimension > 1 {
				start[dimension-1] = math.SmallestNonzeroFloat64
			}
			calls := 0
			result, err := lbfgs.Minimize(ctx, start, func(_ context.Context, x, g []float64) (float64, error) {
				calls++
				// Check the full coordinate copy independently of the output accessors.
				for i, v := range x {
					if math.Float64bits(v) != math.Float64bits(start[i]) {
						t.Errorf("callback coordinate %d changed bits", i)
					}
					g[i] = 0 // Every derivative of the constant objective is exactly zero.
				}
				return 0, nil
			}, plan)
			x, g := point(t, result, err)
			for i, v := range x {
				if math.Float64bits(v) != math.Float64bits(start[i]) || g[i] != 0 {
					t.Fatalf("d=%d m=%d coordinate %d: publication changed bits or gradient", dimension, history, i)
				}
			}
			mustEqualInt(t, calls, 1, "stationary admission callbacks")
			mustEqualInt(t, result.Evaluations, 1, "stationary admission evaluations")
			mustEqualInt(t, result.Iterations, 0, "stationary admission iterations")
			near(t, result.LastStep, 0, 0)
		}
	}
}
