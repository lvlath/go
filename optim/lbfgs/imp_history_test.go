// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test independently reconstructs the dense inverse BFGS operator.
// The oracle consumes accepted external observations and never reads ring slots.
package lbfgs_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

// correction is one detached reference displacement and gradient difference.
type correction struct{ s, y []float64 }

// denseDirection reconstructs H with the literal dense inverse-BFGS update.
// Unlike the production two-loop recursion it multiplies full d-by-d matrices,
// so reversal of either pass, an incorrect gamma, or stale alpha is detectable.
// Cost O(m*d^3), storage O(d^2); used only for d=3 reference problems.
func denseDirection(g []float64, pairs []correction) []float64 {
	d := len(g)
	gamma := 1.0
	if len(pairs) > 0 {
		last := pairs[len(pairs)-1]
		gamma = inner(last.s, last.y) / inner(last.y, last.y)
	}
	h := make([]float64, d*d)
	for i := 0; i < d; i++ {
		h[i*d+i] = gamma
	}
	// Reconstruct from oldest to newest: H <- V H V^T + rho s s^T.
	for _, pair := range pairs {
		rho := 1 / inner(pair.s, pair.y)
		v := make([]float64, d*d)
		for i := 0; i < d; i++ {
			for j := 0; j < d; j++ {
				if i == j {
					v[i*d+j] = 1
				}
				v[i*d+j] -= rho * pair.s[i] * pair.y[j]
			}
		}
		vh := make([]float64, d*d)
		next := make([]float64, d*d)
		for i := 0; i < d; i++ {
			for j := 0; j < d; j++ {
				for k := 0; k < d; k++ {
					vh[i*d+j] += v[i*d+k] * h[k*d+j]
				}
			}
		}
		for i := 0; i < d; i++ {
			for j := 0; j < d; j++ {
				for k := 0; k < d; k++ {
					next[i*d+j] += vh[i*d+k] * v[j*d+k]
				}
				next[i*d+j] += rho * pair.s[i] * pair.s[j]
			}
		}
		h = next
	}
	p := make([]float64, d)
	for i := 0; i < d; i++ {
		for j := 0; j < d; j++ {
			p[i] -= h[i*d+j] * g[j]
		}
	}
	return p
}

// spd3 is a coupled physical least-squares surrogate in three coordinates.
// Its symmetric positive definite Hessian has nonzero off-diagonal couplings.
func spd3(_ context.Context, x, g []float64) (float64, error) {
	z := [3]float64{x[0] - 1, x[1] + 2, x[2] - .5}
	g[0] = 9*z[0] + 2*z[1] + z[2]
	g[1] = 2*z[0] + 5*z[1] + z[2]
	g[2] = z[0] + z[1] + 1.5*z[2]
	return .5 * inner(z[:], g), nil
}

// auditTrace independently identifies the accepted observations using the
// specified scalar inequalities and role-oriented brackets. It compares the
// recorded unit probe against a dense inverse-Hessian reconstruction, then
// tests every later probe against the same independently computed direction.
// The actual callback values, not a second production minimizer, drive the audit.
func auditTrace(t *testing.T, log []observation, plan lbfgs.Plan, r *lbfgs.Result) (float64, int) {
	t.Helper()
	pairs := make([]correction, 0, plan.History)
	current := log[0]
	pos := 1
	acceptedCount, insertions, skips := 0, 0, 0
	worst := 0.0
	for infinity(current.g) > plan.GradInfTol {
		if pos >= len(log) {
			t.Fatal("trace ended before stationarity")
		}
		p := denseDirection(current.g, pairs)
		// The first callback of every new step is the unit trial. Recover its
		// direction from coordinates, then compare it to the dense reference.
		observed := make([]float64, len(p))
		for i := range p {
			observed[i] = log[pos].x[i] - current.x[i]
			worst = math.Max(worst, math.Abs(observed[i]-p[i]))
			near(t, observed[i], p[i], 2e-12)
		}
		d0 := inner(current.g, p)
		if d0 >= 0 {
			t.Fatalf("reference direction is not descending: %g", d0)
		}
		var accepted observation
		var acceptedStep float64
		// The scalar oracle retains only endpoint values, not solver buffers.
		// It checks the next recorded point and recomputes Wolfe independently.
		consume := func(a float64) (observation, bool, bool, float64) {
			if pos >= len(log) {
				t.Fatal("missing expected callback")
			}
			trial := log[pos]
			pos++
			for i := range p {
				near(t, trial.x[i], current.x[i]+a*p[i], 3e-12)
			}
			da := inner(trial.g, p)
			return trial, trial.f <= current.f+plan.C1*a*d0, math.Abs(da) <= -plan.C2*d0, da
		}
		prevA, prevF := 0.0, current.f
		loA, loF, hiA := 0.0, 0.0, 0.0
		for a := 1.0; ; a = math.Min(a*2, plan.MaxStep) {
			trial, armijo, curvature, da := consume(a)
			switch {
			case !armijo || (prevA != 0 && trial.f >= prevF):
				loA, loF, hiA = prevA, prevF, a
			case curvature:
				accepted, acceptedStep = trial, a
			case da >= 0:
				loA, loF, hiA = a, trial.f, prevA
			default:
				prevA, prevF = a, trial.f
				continue
			}
			break
		}
		for acceptedStep == 0 {
			a := loA + (hiA-loA)/2
			trial, armijo, curvature, da := consume(a)
			switch {
			case !armijo || trial.f >= loF:
				hiA = a
			case curvature:
				accepted, acceptedStep = trial, a
			default:
				if da*(hiA-loA) >= 0 {
					hiA = loA
				}
				loA, loF = a, trial.f
			}
		}
		// Independently check the selected point itself, not just the trace order.
		if accepted.f > current.f+plan.C1*acceptedStep*d0 || math.Abs(inner(accepted.g, p)) > -plan.C2*d0 {
			t.Fatal("independent Wolfe rejection")
		}
		pair := correction{make([]float64, len(p)), make([]float64, len(p))}
		for i := range p {
			pair.s[i] = accepted.x[i] - current.x[i]
			pair.y[i] = accepted.g[i] - current.g[i]
		}
		if inner(pair.s, pair.y) > 0 {
			insertions++
			// The reference physically shifts a tiny slice instead of using ring indices.
			if len(pairs) == plan.History {
				copy(pairs, pairs[1:])
				pairs[len(pairs)-1] = pair
			} else {
				pairs = append(pairs, pair)
			}
		} else {
			skips++
		}
		acceptedCount++
		current = accepted
		if acceptedCount == r.Iterations {
			near(t, r.LastStep, acceptedStep, 0)
		}
	}
	mustEqualInt(t, pos, len(log), "all callbacks consumed exactly once")
	mustEqualInt(t, acceptedCount, r.Iterations, "accepted count")
	mustEqualInt(t, skips, r.SkippedPairs, "skipped count")
	mustEqualInt(t, len(log), r.Evaluations, "callback count")
	near(t, r.Value, current.f, 0)
	near(t, r.GradientInf, infinity(current.g), 0)
	return worst, insertions
}

// TestRingWrap forces more than m+2 accepted corrections on a coupled system.
// Dense reconstruction uses only accepted pairs in a shift-based reference queue.
func TestRingWrap(t *testing.T) {
	for _, m := range []int{1, 2, 3, 8} {
		t.Run(fmt.Sprintf("m=%d", m), func(t *testing.T) {
			plan := profile()
			plan.History = m
			plan.C2 = .5
			var log []observation
			r, err := lbfgs.Minimize(context.Background(), []float64{6, -4, 3}, record(spd3, &log), plan)
			x, _ := point(t, r, err)
			vector(t, x, []float64{1, -2, .5}, 1e-8)
			worst, insertions := auditTrace(t, log, plan, r)
			if insertions < m+2 {
				t.Fatalf("only %d insertions; wrap not witnessed", insertions)
			}
			t.Logf("accepted=%d evaluations=%d insertions=%d max absolute direction residual=%.3g", r.Iterations, r.Evaluations, insertions, worst)
		})
	}
}

// TestSkippedPairPreservesHistory witnesses nonpositive rounded displacement
// curvature caused by an unchanged large coordinate. The second accepted pair
// must not replace the first, even with a one-slot ring.
func TestSkippedPairPreservesHistory(t *testing.T) {
	p := profile()
	p.History = 1
	var log []observation
	// Fixed point-indexed value/gradient witnesses are used to exercise the
	// finite-coordinate rounding boundary. The large coordinate never moves.
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		if x[0] != 1e20 {
			return 0, fmt.Errorf("large coordinate unexpectedly changed")
		}
		switch x[1] {
		case 0:
			g[0], g[1] = 1, 1
			return 10, nil
		case -1:
			g[0], g[1] = 1, .5
			return 9, nil
		case -2:
			g[0], g[1] = 0, .5
			return 8, nil
		case -3:
			clear(g)
			return 7, nil
		default:
			return 0, fmt.Errorf("unexpected second coordinate %.17g", x[1])
		}
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{1e20, 0}, record(fn, &log), p)
	x, _ := point(t, r, err)
	vector(t, x, []float64{1e20, -3}, 0)
	mustEqualInt(t, r.SkippedPairs, 1, "skipped rounded curvature")
	mustEqualInt(t, r.Iterations, 3, "accepted steps")
	mustEqualInt(t, r.Evaluations, 4, "callbacks")
	// The first pair s=(0,-1), y=(0,-.5) implies H=2I. The second
	// pair has dot(s,y)=0 and must leave H unchanged, hence third p=(0,-1).
	ref := denseDirection(log[2].g, []correction{{[]float64{0, -1}, []float64{0, -.5}}})
	near(t, log[3].x[1]-log[2].x[1], ref[1], 0)
}
