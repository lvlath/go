// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test verifies nonlinear caller-owned objectives against independent
// small dense references. The solver remains unaware of regression semantics.
package lbfgs_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

// TestRegularizedLogisticObjective uses a fixed engineered 16-record binary
// classification cohort, without importing a future model package. A separate
// two-dimensional Newton reference solves the same regularized likelihood.
func TestRegularizedLogisticObjective(t *testing.T) {
	// Feature columns are bounded engineering scores; the third column is a label.
	rows := [][3]float64{{-1.5, -1, 0}, {-1.2, .3, 0}, {-1, .8, 0}, {-.8, -.4, 0},
		{-.6, .5, 1}, {-.4, -1.2, 0}, {-.2, .1, 0}, {0, 1.1, 1},
		{.1, -.8, 0}, {.3, .2, 1}, {.5, 1.3, 1}, {.7, -.6, 1},
		{.9, .7, 1}, {1.1, -.3, 0}, {1.3, .9, 1}, {1.6, 1.1, 1}}
	const lambda = .15
	// Stable softplus and logistic derivative in the caller's fixed coordinates.
	fn := func(_ context.Context, w, g []float64) (float64, error) {
		clear(g)
		var loss float64
		for _, row := range rows {
			z := w[0]*row[0] + w[1]*row[1]
			var prob float64
			if z >= 0 {
				e := math.Exp(-z)
				prob = 1 / (1 + e)
				loss += (1-row[2])*z + math.Log1p(e)
			} else {
				e := math.Exp(z)
				prob = e / (1 + e)
				loss += -row[2]*z + math.Log1p(e)
			}
			delta := prob - row[2]
			g[0] += delta * row[0]
			g[1] += delta * row[1]
		}
		n := float64(len(rows))
		for i := range w {
			g[i] = g[i]/n + lambda*w[i]
		}
		return loss/n + lambda*inner(w, w)/2, nil
	}
	plan := profile()
	plan.GradInfTol = 1e-9
	var log []observation
	r, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, record(fn, &log), plan)
	x, g := point(t, r, err)
	// Independent Newton: form the literal 2x2 Hessian of the mean log loss,
	// use a closed-form linear solve and a fixed bounded iteration limit.
	var w [2]float64
	converged := false
	for k := 0; k < 30; k++ {
		grad := [2]float64{lambda * w[0], lambda * w[1]}
		a, b, c := lambda, 0.0, lambda
		n := float64(len(rows))
		for _, row := range rows {
			z := w[0]*row[0] + w[1]*row[1]
			prob := 1 / (1 + math.Exp(-z))
			e := (prob - row[2]) / n
			v := prob * (1 - prob) / n
			grad[0] += row[0] * e
			grad[1] += row[1] * e
			a += row[0] * row[0] * v
			b += row[0] * row[1] * v
			c += row[1] * row[1] * v
		}
		if infinity(grad[:]) < 1e-14 {
			converged = true
			break
		}
		det := a*c - b*b
		if !(det > 0) {
			t.Fatal("independent Hessian lost positive definiteness")
		}
		w[0] -= (c*grad[0] - b*grad[1]) / det
		w[1] -= (a*grad[1] - b*grad[0]) / det
	}
	if !converged {
		t.Fatal("independent Newton reference did not converge")
	}
	vector(t, x, w[:], 1e-8)
	if infinity(g) > plan.GradInfTol {
		t.Fatal("gradient criterion not met")
	}
	// The independent Hessian is uniformly bounded below by lambda*I, so
	// the Euclidean coefficient error is bounded by ||g||_2/lambda (plus rounding).
	if math.Hypot(x[0]-w[0], x[1]-w[1]) > math.Hypot(g[0], g[1])/lambda+1e-12 {
		t.Fatal("strong convexity residual bound violated")
	}
	worst, _ := auditTrace(t, log, plan, r)
	t.Logf("logistic: value=%.12g gradient-inf=%.3g evaluations=%d dense-direction residual=%.3g", r.Value, r.GradientInf, r.Evaluations, worst)
}

// TestRosenbrock checks a nonconvex curved valley rather than only SPD quadratics.
// Its unique global minimizer is known analytically; success still uses the
// computed gradient criterion, not a special-case target inside the solver.
func TestRosenbrock(t *testing.T) {
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		a := 1 - x[0]
		b := x[1] - x[0]*x[0]
		g[0] = -2*a - 400*x[0]*b
		g[1] = 200 * b
		return a*a + 100*b*b, nil
	}
	p := profile()
	p.MaxIterations = 400
	p.MaxEvaluations = 4001
	// The small explicit step cap is genuinely insufficient in the curved valley.
	// A failure must not trigger an automatic restart or a hidden change of plan.
	r, err := lbfgs.Minimize(context.Background(), []float64{-1.2, 1}, fn, p)
	failure(t, r, err, lbfgs.ErrLineSearch)
	// A caller-selected wider search admits the required expansion without
	// changing the stopping tolerance, objective or inverse-Hessian recurrence.
	p.MaxStep = 1024
	r, err = lbfgs.Minimize(context.Background(), []float64{-1.2, 1}, fn, p)
	x, _ := point(t, r, err)
	vector(t, x, []float64{1, 1}, 1e-7)
	if r.Value > 1e-14 {
		t.Fatalf("Rosenbrock residual=%g", r.Value)
	}
}

// TestLogCoordinateThermalModel checks nonlinear parameter recovery in two
// different coordinate systems against a closed-form, observation-derived witness.
// The noiseless fixture separates numerical stationarity from noisy model fit;
// the oracle uses two physical readings, not an internal LBFGS operation.
func TestLogCoordinateThermalModel(t *testing.T) {
	const (
		ambient   = 18.0 // Independently known temperature in degrees C.
		amplitude = 27.0 // Initial temperature excess in degrees C.
		tau       = 14.0 // Physical relaxation time in minutes.
		count     = 12   // Number of fixed observations.
		interval  = 3.0  // Sampling interval in minutes.
		lossScale = 20.0 // Fixed residual normalization in degrees C.
		gradTol   = 1e-10
		paramTol  = 1e-6 // Absolute tolerance in physical degrees C or minutes.
	)
	// Build the observation vector once, independently of the solver coordinates.
	var measured [count]float64
	for i := range measured {
		measured[i] = ambient + amplitude*math.Exp(-float64(i)*interval/tau)
	}
	// Eliminate amplitude at t=0, then solve the observed exponential ratio for tau.
	wantA := measured[0] - ambient
	wantTau := -interval / math.Log((measured[1]-ambient)/wantA)
	for _, basis := range []struct {
		name       string
		aRef, tRef float64
	}{
		{name: "lower-reference", aRef: 15, tRef: 8},
		{name: "upper-reference", aRef: 35, tRef: 25},
	} {
		t.Run(basis.name, func(t *testing.T) {
			// A and tau remain positive; the solver sees dimensionless log parameters.
			fn := func(ctx context.Context, z, g []float64) (float64, error) {
				a, timeConstant := basis.aRef*math.Exp(z[0]), basis.tRef*math.Exp(z[1])
				// Set both gradient entries; no previous evaluation may leak into this one.
				clear(g)
				var f float64
				for i, y := range measured {
					if err := ctx.Err(); err != nil {
						return 0, err
					}
					u := float64(i) * interval / timeConstant
					excess := a * math.Exp(-u)
					r := (ambient + excess - y) / lossScale
					f += r * r / 2
					g[0] += r * excess / lossScale
					g[1] += r * excess * u / lossScale
				}
				// Normalize the objective and both chain-rule derivatives consistently.
				g[0] /= count
				g[1] /= count
				return f / count, nil
			}
			plan := profile()
			plan.GradInfTol = gradTol
			result, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, fn, plan)
			z, g := point(t, result, err)
			a, timeConstant := basis.aRef*math.Exp(z[0]), basis.tRef*math.Exp(z[1])
			// Compare detached physical parameters with the independent two-reading law.
			vector(t, []float64{a, timeConstant}, []float64{wantA, wantTau}, paramTol)
			if infinity(g) > gradTol || result.Value > 1e-16 {
				t.Fatalf("thermal objective not stationary: value=%g gradient=%v", result.Value, g)
			}
			// Independent physical prediction on a time beyond the training window.
			future := float64(count) * interval
			got := ambient + a*math.Exp(-future/timeConstant)
			want := ambient + wantA*math.Exp(-future/wantTau)
			if math.Abs(got-want) > paramTol {
				t.Fatalf("frozen physical prediction=%g, want %g", got, want)
			}
		})
	}
}
