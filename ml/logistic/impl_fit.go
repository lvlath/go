// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import (
	"context"
	"errors"
	"github.com/lvlath/go/optim/lbfgs"
	"math"
)

const gradTol = 1e-8

func fit(ctx context.Context, d Data, p Plan, k int) (*FitResult, error) {
	w := make([]float64, d.Cols+1)
	w[0] = math.Log(float64(k)+p.BalancedPriorMass/2) - math.Log(float64(d.Rows-k)+p.BalancedPriorMass/2)
	fn := func(c context.Context, x, g []float64) (float64, error) { return evaluate(c, d, p, x, g) }
	r, e := lbfgs.Minimize(ctx, w, fn, lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: gradTol, C1: 1e-4, C2: 0.9, MaxStep: 64})
	if e != nil {
		return nil, errors.Join(ErrSolver, e)
	}
	w, e = r.Point()
	if e != nil {
		return nil, errors.Join(ErrSolver, e)
	}
	old, e := r.Gradient()
	if e != nil {
		return nil, errors.Join(ErrSolver, e)
	}
	g := make([]float64, len(w))
	f, e := fn(ctx, w, g)
	if e != nil {
		return nil, e
	}
	if f != r.Value {
		return nil, ErrNumeric
	}
	norm := 0.0
	for j, v := range g {
		if v != old[j] {
			return nil, ErrNumeric
		}
		norm = math.Max(norm, math.Abs(v))
	}
	if norm > gradTol || norm != r.GradientInf {
		return nil, ErrNumeric
	}
	out := &FitResult{Objective: f, GradientInf: norm, Iterations: r.Iterations, Evaluations: r.Evaluations, Rows: d.Rows, Positives: k, SingleClass: k == 0 || k == d.Rows, StrictlySeparatedAtFit: k > 0 && k < d.Rows}
	for i, y := range d.Y {
		z, e := logit(ctx, w, d.X[i*d.Cols:(i+1)*d.Cols])
		if e != nil {
			return nil, e
		}
		out.MaxAbsLogit = math.Max(out.MaxAbsLogit, math.Abs(z))
		if (y == 1 && z <= 0) || (y == 0 && z >= 0) {
			out.StrictlySeparatedAtFit = false
		}
	}
	if e := ctx.Err(); e != nil {
		return nil, e
	}
	out.Model = &Model{weights: w}
	return out, nil
}
