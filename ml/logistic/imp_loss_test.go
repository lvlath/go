// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic_test checks the numerical contract through fitted models.
// Exact rational and small dense references remain independent from production helpers.
package logistic_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/ml/logistic"
	"github.com/lvlath/go/optim/lbfgs"
)

// TestExtremes checks that prediction preserves extreme finite logits and rounded probabilities.
func TestExtremes(t *testing.T) {
	ctx := context.Background()
	r, e := logistic.Fit(ctx, logistic.Data{Rows: 2, Cols: 1, X: []float64{-1, 1}, Y: []uint8{0, 1}}, logistic.Plan{L2: 1})
	if e != nil {
		t.Fatal(e)
	}
	w, e := r.Model.Coefficients()
	if e != nil {
		t.Fatal(e)
	}
	for _, z := range []float64{-1000, 40, 1000} {
		p, e := r.Model.Predict(ctx, []float64{(z - w[0]) / w[1]})
		if e != nil || math.Abs(p.Logit-z) > 1e-12 || math.IsNaN(p.Probability) {
			t.Fatalf("%+v %v", p, e)
		}
		if z == 1000 && p.Probability != 1 || z == -1000 && p.Probability != 0 {
			t.Fatal(p)
		}
	}
}

// TestFiniteDifferences checks the independent analytic gradient against central differences and
// compares its stationarity and value to the actual fitted objective (moderate logits only).
func TestFiniteDifferences(t *testing.T) {
	d, p := oracleFixture(7)
	r := mustFit(t, d, p)
	w := mustWeights(t, r.Model)
	for index, point := range [][]float64{w, {0.4, -0.3, 0.2, 0.7, -0.1}} {
		f, g, _ := referenceEvaluate(d, p, point)
		if index == 0 {
			mustClose(t, r.Objective, f/float64(d.Rows), 3e-14, "fitted objective")
		}
		const step = 1e-5
		for j := range point {
			lo, hi := append([]float64(nil), point...), append([]float64(nil), point...)
			lo[j] -= step
			hi[j] += step
			fLo, _, _ := referenceEvaluate(d, p, lo)
			fHi, _, _ := referenceEvaluate(d, p, hi)
			mustClose(t, (fHi-fLo)/(2*step*float64(d.Rows)), g[j]/float64(d.Rows), 1e-7, "central difference")
		}
	}
	// Independent analytic witnesses; extreme loss is not a public arbitrary-point evaluation API.
	mustClose(t, referenceLoss(1000, 0), 1000, 0, "wrong positive margin")
	mustClose(t, referenceLoss(-1000, 1), 1000, 0, "wrong negative margin")
	if referenceResidual(40, 1) >= 0 {
		t.Fatal("positive label lost its negative tail")
	}
}

// TestWideGradientReplay forces overflow of several raw derivative sums, followed by exact cancellation.
// It also supplies products that round to zero before accumulation. All true derivatives are zero.
func TestWideGradientReplay(t *testing.T) {
	const n = 8
	m, tiny := math.MaxFloat64, math.SmallestNonzeroFloat64
	d := logistic.Data{Rows: n, Cols: 3, X: make([]float64, n*3), Y: []uint8{0, 0, 0, 0, 1, 1, 1, 1}}
	for i := 0; i < n; i++ {
		copy(d.X[i*3:], []float64{m, -m, tiny})
	}
	p := logistic.Plan{L2: 1, BalancedPriorMass: 1}
	r := mustFit(t, d, p)
	mustEqualInt(t, r.Iterations, 0, "wide stationary iterations")
	mustEqualInt(t, r.Evaluations, 1, "wide stationary evaluations")
	mustClose(t, r.GradientInf, 0, 0, "wide cancellation")
	mustClose(t, r.Objective, 1.125*math.Log(2), 2e-15, "wide objective")
	for _, v := range mustWeights(t, r.Model) {
		mustClose(t, v, 0, 0, "zero coefficient")
	}
	// Sweep logical gates on the actual wide replay, including post-solve verification.
	base := newPollContext(0)
	_, err := logistic.Fit(base, d, p)
	base.cancel()
	if err != nil {
		t.Fatal(err)
	}
	for at := 1; at <= base.calls; at++ {
		c := newPollContext(at)
		r, err := logistic.Fit(c, d, p)
		c.cancel()
		if r != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("wide gate %d: %v %v", at, r, err)
		}
	}
}

// TestWidePredictReplay checks exact cancellation of overflowing products and subnormal product recovery.
// The fitted slopes are obtained only from successful Fit, never injected into private model storage.
func TestWidePredictReplay(t *testing.T) {
	d := logistic.Data{Rows: 2, Cols: 2, X: []float64{-1, -1, 1, 1}, Y: []uint8{0, 1}}
	r := mustFit(t, d, logistic.Plan{L2: 0.01})
	w := mustWeights(t, r.Model)
	if w[1] <= 1 || w[2] <= 1 {
		t.Fatalf("fixture needs slopes above one: %v", w)
	}
	row := []float64{math.MaxFloat64, -math.MaxFloat64}
	p := mustPredict(t, r.Model, row)
	mustClose(t, p.Logit, referenceLogit(w, row), 0, "overflow cancellation")
	prediction, err := r.Model.Predict(context.Background(), []float64{math.MaxFloat64, math.MaxFloat64})
	mustNilState(t, prediction, true, "unrepresentable logit")
	mustErrorIs(t, err, logistic.ErrNumeric)
	base := newPollContext(0)
	_, err = r.Model.Predict(base, row)
	base.cancel()
	if err != nil {
		t.Fatal(err)
	}
	for at := 1; at <= base.calls; at++ {
		c := newPollContext(at)
		v, err := r.Model.Predict(c, row)
		c.cancel()
		if v != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("predict gate %d: %v %v", at, v, err)
		}
	}
	// Both individual products round to zero, but their exact sum rounds to a nonzero subnormal.
	small := mustFit(t, d, logistic.Plan{L2: 1})
	w = mustWeights(t, small.Model)
	row = []float64{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64}
	want := referenceLogit(w, row)
	if want == 0 || w[1]*row[0] != 0 || w[2]*row[1] != 0 {
		t.Fatalf("subnormal fixture: %v %g", w, want)
	}
	p = mustPredict(t, small.Model, row)
	mustClose(t, p.Logit, want, 0, "subnormal recovery")
}

// TestWideObjectiveAndSolverCause drives an oversized trial through the actual optimizer.
// Wrong-margin loss sums overflow before division; exact mean may be finite while a large penalty is not.
func TestWideObjectiveAndSolverCause(t *testing.T) {
	d := logistic.Data{Rows: 8, Cols: 1, X: []float64{1e155, 1e155, 1e155, 1e155, 1e155, 1e155, -8e153, 8e153}, Y: []uint8{0, 0, 0, 1, 1, 1, 0, 1}}
	for _, c := range []struct {
		l2   float64
		want error
	}{{1, lbfgs.ErrLineSearch}, {1e6, logistic.ErrNumeric}} {
		ctx := newPollContext(0)
		r, err := logistic.Fit(ctx, d, logistic.Plan{L2: c.l2})
		ctx.cancel()
		mustNilState(t, r, true, "unaccepted trial")
		mustErrorIs(t, err, logistic.ErrSolver)
		mustErrorIs(t, err, c.want)
		if c.l2 == 1e6 {
			mustErrorIs(t, err, lbfgs.ErrObjective)
			// Cover cancellation while the objective itself is replayed and finalized.
			for at := 1; at <= ctx.calls; at++ {
				cctx := newPollContext(at)
				v, e := logistic.Fit(cctx, d, logistic.Plan{L2: c.l2})
				cctx.cancel()
				if v != nil || !errors.Is(e, context.Canceled) {
					t.Fatalf("objective gate %d: %v %v", at, v, e)
				}
			}
		}
	}
}

// TestPositiveTailAtForty constructs an actual one-step L-BFGS solve at logits 40 and 41.
// The second slope starts at zero and its tiny residual is the dominant final gradient coordinate.
// Replacing -sigmoid(-z) by sigmoid(z)-1 halves this observable gradient because only negative
// rows would retain their tails; ordinary coefficient-only tolerances would miss that defect.
func TestPositiveTailAtForty(t *testing.T) {
	const amplification = 1e9
	const targetSlope = 4.0
	// Signed features sum to 24 in the first coordinate and zero in the second.
	// At the zero point, the first gradient is exactly -4; the unit trial is (0,4,0).
	d := logistic.Data{Rows: 6, Cols: 2, X: []float64{
		-10, -amplification, 10, amplification,
		-10.25, amplification, 10.25, -amplification,
		-3.75, 0, 3.75, 0,
	}, Y: []uint8{0, 1, 0, 1, 0, 1}}
	// Select a positive penalty that cancels the first slope derivative at the unit trial.
	r40 := -referenceResidual(40, 1)
	r41 := -referenceResidual(41, 1)
	r15 := -referenceResidual(15, 1)
	lambda := (10*r40 + 10.25*r41 + 3.75*r15) / (3 * targetSlope)
	r := mustFit(t, d, logistic.Plan{L2: lambda})
	w := mustWeights(t, r.Model)
	mustEqualInt(t, r.Iterations, 1, "unit trial accepted")
	mustEqualInt(t, r.Evaluations, 2, "callback count")
	mustClose(t, w[0], 0, 0, "intercept symmetry")
	mustClose(t, w[1], targetSlope, 0, "unit step slope")
	mustClose(t, w[2], 0, 0, "second slope")
	mustClose(t, r.MaxAbsLogit, 41, 0, "large training margin")
	want := amplification * (r40 - r41) / 3
	// Expected norm is about 9e-10, safely below the solver's 1e-8 tolerance but nonzero.
	mustClose(t, r.GradientInf, want, 2e-22, "observable positive-label gradient tail")
	if r.GradientInf == 0 || !r.StrictlySeparatedAtFit {
		t.Fatal("lost finite tail or strict margin")
	}
}

// TestWrongMarginsAtThousand makes both wrong-sign extreme losses part of a successful Fit.
// Thousands of moderate correct rows offset one wrong pair; the independently chosen positive L2
// makes the first unit trial stationary, so the objective and maximum margin are publicly observable.
func TestWrongMarginsAtThousand(t *testing.T) {
	const pairs = 5000
	const wrongMargin = -1000.0
	// Signed margins are +1 for pairs-1 rows and -1000 for the exceptional pair.
	// w² = mean(signed margin)/2 makes the initial descent direction the target slope.
	w := math.Sqrt((float64(pairs-1) + wrongMargin) / (2 * pairs))
	d := logistic.Data{Rows: 2 * pairs, Cols: 1, X: make([]float64, 2*pairs), Y: make([]uint8, 2*pairs)}
	for i := 0; i < pairs; i++ {
		margin := 1.0
		if i == pairs-1 {
			margin = wrongMargin
		}
		d.X[2*i], d.X[2*i+1] = -margin/w, margin/w
		d.Y[2*i+1] = 1
	}
	lambda := (-float64(pairs-1)*referenceResidual(1, 1) + wrongMargin) / (pairs * w * w)
	r := mustFit(t, d, logistic.Plan{L2: lambda})
	mustEqualInt(t, r.Iterations, 1, "extreme unit trial")
	mustClose(t, r.MaxAbsLogit, 1000, 2e-12, "uncut training logit")
	mustEqualBool(t, r.StrictlySeparatedAtFit, false, "wrong training pair")
	want := (float64(pairs-1)*referenceLoss(1, 1)+1000)/pairs + lambda*w*w/2
	mustClose(t, r.Objective, want, 2e-14, "two extreme wrong-label losses")
	p0 := mustPredict(t, r.Model, d.X[d.Rows-2:d.Rows-1])
	p1 := mustPredict(t, r.Model, d.X[d.Rows-1:])
	mustClose(t, p0.Logit, 1000, 2e-12, "wrong zero logit")
	mustClose(t, p1.Logit, -1000, 2e-12, "wrong one logit")
}
