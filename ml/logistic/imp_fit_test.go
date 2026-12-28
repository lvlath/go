// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic_test tests the public fitting, admission and publication contract.
// No private kernel access or solver substitution is used.
package logistic_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/lvlath/go/ml/logistic"
)

// TestSingleClassPrior checks the exact anchored intercept law for every count in four rows.
func TestSingleClassPrior(t *testing.T) {
	for k := 0; k <= 4; k++ {
		y := make([]uint8, 4)
		for i := 0; i < k; i++ {
			y[i] = 1
		}
		d := logistic.Data{Rows: 4, Cols: 1, X: make([]float64, 4), Y: y}
		r, e := logistic.Fit(context.Background(), d, logistic.Plan{L2: 1, BalancedPriorMass: 1})
		if e != nil {
			t.Fatal(e)
		}
		p, e := r.Model.Predict(context.Background(), []float64{0})
		if e != nil || math.Abs(p.Probability-(float64(k)+.5)/5) > 2e-15 || r.SingleClass != (k == 0 || k == 4) {
			t.Fatalf("k=%d result=%+v prediction=%+v error=%v", k, r, p, e)
		}
		w := mustWeights(t, r.Model)
		mustClose(t, w[0], math.Log(float64(k)+0.5)-math.Log(float64(4-k)+0.5), 2e-15, "analytic intercept")
		mustClose(t, w[1], 0, 0, "zero slope")
		mustClose(t, r.GradientInf, 0, 2e-15, "stationary gradient")
		mustEqualInt(t, r.Iterations, 0, "initial stationarity")
		mustEqualInt(t, r.Evaluations, 1, "verification excluded from callback count")
		mustEqualBool(t, r.StrictlySeparatedAtFit, false, "zero-feature separation")
		if k == 2 && math.Abs(r.Objective-1.25*math.Log(2)) > 2e-15 {
			t.Fatal(r.Objective)
		}
		if k == 0 || k == 4 {
			_, e = logistic.Fit(context.Background(), d, logistic.Plan{L2: 1})
			if !errors.Is(e, logistic.ErrSingleClass) {
				t.Fatal(e)
			}
		}
	}
}

// TestSeparatedSlope anchors the independent bisection root and label inversion law.
func TestSeparatedSlope(t *testing.T) {
	d := logistic.Data{Rows: 2, Cols: 1, X: []float64{-1, 1}, Y: []uint8{0, 1}}
	root := separatedRoot()
	for _, sign := range []float64{1, -1} {
		r, e := logistic.Fit(context.Background(), d, logistic.Plan{L2: 1})
		if e != nil {
			t.Fatal(e)
		}
		w, e := r.Model.Coefficients()
		if e != nil || math.Abs(w[0]) > 2e-8 || math.Abs(w[1]-sign*root) > 2e-8 || !r.StrictlySeparatedAtFit {
			t.Fatalf("%v %v", w, e)
		}
		w[1] = 99
		p, e := r.Model.Predict(context.Background(), []float64{1})
		if e != nil || math.Abs(p.Logit-sign*root) > 2e-8 {
			t.Fatalf("%+v %v", p, e)
		}
		d.Y[0], d.Y[1] = d.Y[1], d.Y[0]
	}
}

// TestAdmission protects the original sentinel precedence and nil-model cases.
func TestAdmission(t *testing.T) {
	ctx := context.Background()
	p := logistic.Plan{L2: 1}
	cases := []struct {
		d    logistic.Data
		p    logistic.Plan
		want error
	}{{logistic.Data{}, logistic.Plan{}, logistic.ErrInvalidPlan}, {logistic.Data{}, p, logistic.ErrBadShape}, {logistic.Data{Rows: math.MaxInt, Cols: 2}, p, logistic.ErrResource}, {logistic.Data{Rows: 1, Cols: 1}, p, logistic.ErrBadShape}, {logistic.Data{Rows: 1, Cols: 1, X: []float64{math.NaN()}, Y: []uint8{2}}, p, logistic.ErrLabel}, {logistic.Data{Rows: 1, Cols: 1, X: []float64{math.NaN()}, Y: []uint8{0}}, p, logistic.ErrNaNInf}}
	for _, c := range cases {
		r, e := logistic.Fit(ctx, c.d, c.p)
		if r != nil || !errors.Is(e, c.want) {
			t.Fatalf("%v %v want %v", r, e, c.want)
		}
	}
	var m *logistic.Model
	if _, e := m.Coefficients(); !errors.Is(e, logistic.ErrNilModel) {
		t.Fatal(e)
	}
	if _, e := m.Predict(nil, nil); !errors.Is(e, logistic.ErrNilContext) {
		t.Fatal(e)
	}
	if _, e := m.Predict(ctx, nil); !errors.Is(e, logistic.ErrNilModel) {
		t.Fatal(e)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, e := logistic.Fit(c, logistic.Data{}, p); !errors.Is(e, context.Canceled) {
		t.Fatal(e)
	}
}

// TestNewtonOracle compares the real fixed solver with an independently scaled dense Newton system.
// The comparison covers coefficients, objective, full gradient norm and both application thresholds.
func TestNewtonOracle(t *testing.T) {
	for index := 0; index < 12; index++ {
		t.Run(fmt.Sprintf("fixture_%02d", index), func(t *testing.T) {
			d, p := oracleFixture(index)
			want := referenceNewton(t, d, p)
			r := mustFit(t, d, p)
			got := mustWeights(t, r.Model)
			n := float64(d.Rows)
			f, gradient, _ := referenceEvaluate(d, p, got)
			fWant, _, _ := referenceEvaluate(d, p, want)
			mustClose(t, r.Objective, f/n, 3e-14, "mean objective")
			mustClose(t, r.Objective, fWant/n, 3e-13, "Newton objective")
			mustClose(t, r.GradientInf, normInf(gradient)/n, 3e-14, "gradient infinity norm")
			// Moderate well-conditioned fixtures permit a small coefficient tolerance, not exact equality.
			for j := range got {
				mustClose(t, got[j], want[j], 5e-7, "Newton coefficient")
			}
			var l2Norm, maxDiff, maxLogit float64
			var crossings [2]int
			separated := !r.SingleClass
			positives := 0
			for i, y := range d.Y {
				row := d.X[i*d.Cols : (i+1)*d.Cols]
				prediction := mustPredict(t, r.Model, row)
				z := referenceLogit(want, row)
				probability := referenceResidual(z, 0)
				maxDiff = math.Max(maxDiff, math.Abs(prediction.Probability-probability))
				maxLogit = math.Max(maxLogit, math.Abs(prediction.Logit))
				separated = separated && (2*float64(y)-1)*prediction.Logit > 0
				positives += int(y)
				for k, threshold := range []float64{0.5, 0.6} {
					if (prediction.Probability >= threshold) != (probability >= threshold) {
						crossings[k]++
						// A numerical crossing is only tolerable within the probability comparison tolerance.
						mustClose(t, probability, threshold, 2e-7, "threshold proximity")
					}
				}
			}
			for _, v := range gradient {
				l2Norm = math.Hypot(l2Norm, v)
			}
			mustClose(t, maxDiff, 0, 2e-7, "Newton probability difference")
			mustClose(t, r.MaxAbsLogit, maxLogit, 0, "max logit")
			mustEqualInt(t, r.Positives, positives, "positives")
			mustEqualInt(t, r.Rows, d.Rows, "rows")
			mustEqualBool(t, r.StrictlySeparatedAtFit, separated, "strict separation")
			t.Logf("mean gradient_inf=%.3g sum gradient_l2=%.3g max probability delta=%.3g crossings=%v", r.GradientInf, l2Norm, maxDiff, crossings)
		})
	}
}

// TestNilabilityAndWrappers protects structural typed-nil behavior and exact facade equivalence.
func TestNilabilityAndWrappers(t *testing.T) {
	var fit *logistic.FitResult
	var prediction *logistic.PredictionResult
	var model *logistic.Model
	for _, value := range []any{fit, prediction, model, nil} {
		mustNilState(t, value, true, "typed nil")
	}
	for _, value := range []any{&logistic.FitResult{}, &logistic.PredictionResult{}, &logistic.Model{}} {
		mustNilState(t, value, false, "allocated zero")
	}
	ctx := context.Background()
	for _, m := range []*logistic.Model{nil, {}} {
		w, err := m.Coefficients()
		mustErrorIs(t, err, logistic.ErrNilModel)
		if w != nil {
			t.Fatal(w)
		}
		v, err := m.PredictProbability(ctx, nil)
		mustErrorIs(t, err, logistic.ErrNilModel)
		mustClose(t, v, 0, 0, "failed projection")
	}
	d, _ := oracleFixture(0)
	p := logistic.Plan{L2: 1}
	r := mustFit(t, d, p)
	wrapped, err := logistic.FitL2(ctx, d, p.L2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mustWeights(t, r.Model), mustWeights(t, wrapped.Model)) || r.Objective != wrapped.Objective || r.Evaluations != wrapped.Evaluations {
		t.Fatal("FitL2 changed canonical output")
	}
	x := d.X[:d.Cols]
	v, err := wrapped.Model.PredictProbability(ctx, x)
	if err != nil {
		t.Fatal(err)
	}
	mustClose(t, v, mustPredict(t, r.Model, x).Probability, 0, "projection")
	_, err = logistic.FitL2(ctx, logistic.Data{Rows: 1, Cols: 1, X: []float64{0}, Y: []uint8{0}}, 1)
	mustErrorIs(t, err, logistic.ErrSingleClass)
}

// TestAdmissionBoundaries anchors plan endpoints, resource division and per-row precedence.
func TestAdmissionBoundaries(t *testing.T) {
	ctx := context.Background()
	d := logistic.Data{Rows: 2, Cols: 1, X: []float64{0, math.Copysign(0, -1)}, Y: []uint8{0, 1}}
	for _, l2 := range []float64{1e-12, 1e6} {
		for _, prior := range []float64{0, 1e-9, 1e6} {
			r := mustFit(t, d, logistic.Plan{L2: l2, BalancedPriorMass: prior})
			mustEqualInt(t, r.Evaluations, 1, "stationary evaluations")
			mustClose(t, r.GradientInf, 0, 0, "stationary gradient")
		}
	}
	for _, p := range []logistic.Plan{{L2: math.NaN()}, {L2: math.Inf(1)}, {L2: -1}, {L2: math.Nextafter(1e-12, 0)}, {L2: math.Nextafter(1e6, math.Inf(1))}, {L2: 1, BalancedPriorMass: math.NaN()}, {L2: 1, BalancedPriorMass: math.Inf(-1)}, {L2: 1, BalancedPriorMass: -1}, {L2: 1, BalancedPriorMass: math.Nextafter(1e-9, 0)}, {L2: 1, BalancedPriorMass: math.Nextafter(1e6, math.Inf(1))}} {
		r, err := logistic.Fit(ctx, logistic.Data{}, p)
		mustNilState(t, r, true, "invalid plan")
		mustErrorIs(t, err, logistic.ErrInvalidPlan)
	}
	p := logistic.Plan{L2: 1}
	for _, c := range []struct {
		d   logistic.Data
		err error
	}{
		{logistic.Data{Rows: -1, Cols: math.MaxInt}, logistic.ErrBadShape},
		{logistic.Data{Rows: 1, Cols: 0}, logistic.ErrBadShape},
		{logistic.Data{Rows: 1, Cols: 4097}, logistic.ErrResource},
		{logistic.Data{Rows: 4097, Cols: 4096}, logistic.ErrResource},
		{logistic.Data{Rows: 4096, Cols: 4096}, logistic.ErrBadShape},
		{logistic.Data{Rows: 1, Cols: 1, X: []float64{0}}, logistic.ErrBadShape},
		{logistic.Data{Rows: 2, Cols: 1, X: []float64{math.Inf(-1), 0}, Y: []uint8{0, 2}}, logistic.ErrNaNInf},
		{logistic.Data{Rows: 2, Cols: 1, X: []float64{0, math.Inf(1)}, Y: []uint8{0, 2}}, logistic.ErrLabel},
		{logistic.Data{Rows: 2, Cols: 1, X: []float64{0, math.Inf(1)}, Y: []uint8{0, 0}}, logistic.ErrNaNInf},
	} {
		r, err := logistic.Fit(ctx, c.d, p)
		mustNilState(t, r, true, "invalid data")
		mustErrorIs(t, err, c.err)
	}
	r, err := logistic.Fit(nil, logistic.Data{}, logistic.Plan{})
	mustNilState(t, r, true, "nil context")
	mustErrorIs(t, err, logistic.ErrNilContext)
	m := mustFit(t, d, p).Model
	for _, c := range []struct {
		row []float64
		err error
	}{
		{nil, logistic.ErrBadShape}, {[]float64{math.NaN(), 0}, logistic.ErrBadShape}, {[]float64{math.NaN()}, logistic.ErrNaNInf}, {[]float64{math.Inf(1)}, logistic.ErrNaNInf}, {[]float64{math.Inf(-1)}, logistic.ErrNaNInf},
	} {
		prediction, err := m.Predict(ctx, c.row)
		mustNilState(t, prediction, true, "prediction admission")
		mustErrorIs(t, err, c.err)
	}
}

// TestCancellationAtEveryGate exercises each logical gate on a stationary fit, including re-verification.
// It uses no timer or concurrent input mutation; the model must never escape on cancellation.
func TestCancellationAtEveryGate(t *testing.T) {
	d := logistic.Data{Rows: 4, Cols: 2, X: []float64{1, 2, 1, 2, 1, 2, 1, 2}, Y: []uint8{0, 1, 0, 1}}
	p := logistic.Plan{L2: 1, BalancedPriorMass: 1}
	baseline := newPollContext(0)
	r, err := logistic.Fit(baseline, d, p)
	baseline.cancel()
	if err != nil {
		t.Fatal(err)
	}
	mustEqualInt(t, r.Evaluations, 1, "solver evaluations excluding verification")
	var wrapped, direct int
	for at := 1; at <= baseline.calls; at++ {
		c := newPollContext(at)
		result, err := logistic.Fit(c, d, p)
		c.cancel()
		if result != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("gate %d/%d result=%v error=%v", at, baseline.calls, result, err)
		}
		if errors.Is(err, logistic.ErrSolver) {
			wrapped++
		} else {
			direct++
		}
	}
	if wrapped == 0 || direct == 0 {
		t.Fatalf("wrapped=%d direct=%d", wrapped, direct)
	}
	// A row wider than one stride must expose a cancellation gate beyond its first cell.
	wide := logistic.Data{Rows: 1, Cols: 4096, X: make([]float64, 4096), Y: []uint8{0}}
	c := newPollContext(4)
	result, err := logistic.Fit(c, wide, p)
	c.cancel()
	mustNilState(t, result, true, "wide validation cancellation")
	mustErrorIs(t, err, context.Canceled)
}

// TestOwnershipAndConcurrentRead verifies that no training or coefficient slice remains aliased.
// Workers return indexed errors/results; the owner goroutine performs all assertions.
func TestOwnershipAndConcurrentRead(t *testing.T) {
	d, p := oracleFixture(4)
	r := mustFit(t, d, p)
	w := mustWeights(t, r.Model)
	row := append([]float64(nil), d.X[:d.Cols]...)
	want := mustPredict(t, r.Model, row)
	clear(d.X)
	clear(d.Y)
	copyWeights := mustWeights(t, r.Model)
	clear(copyWeights)
	if !slices.Equal(w, mustWeights(t, r.Model)) {
		t.Fatal("model aliases coefficients or sample")
	}
	const workers = 24
	type outcome struct {
		p   *logistic.PredictionResult
		err error
		w   []float64
	}
	out := make([]outcome, workers)
	var wg sync.WaitGroup
	for i := range out {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			out[i].p, out[i].err = r.Model.Predict(context.Background(), row)
			if out[i].err == nil {
				out[i].w, out[i].err = r.Model.Coefficients()
			}
		}(i)
	}
	wg.Wait()
	for i, v := range out {
		if v.err != nil || v.p == nil || *v.p != want || !slices.Equal(v.w, w) {
			t.Fatalf("worker %d: %+v", i, v)
		}
	}
}

// FuzzAdmissionShape checks dimension admission without allocating from untrusted fuzz sizes.
func FuzzAdmissionShape(f *testing.F) {
	for _, seed := range [][2]int{{0, 0}, {-1, 1}, {1, 4097}, {math.MaxInt, math.MaxInt}, {4097, 4096}, {1, 1}} {
		f.Add(seed[0], seed[1])
	}
	f.Fuzz(func(t *testing.T, n, d int) {
		r, err := logistic.Fit(context.Background(), logistic.Data{Rows: n, Cols: d}, logistic.Plan{L2: 1})
		if r != nil || err == nil {
			t.Fatalf("admitted shape with absent payload: %d x %d", n, d)
		}
		if n < 1 || d < 1 {
			mustErrorIs(t, err, logistic.ErrBadShape)
		} else if n > 1_000_000 || d > 4096 || n > 16_777_216/d {
			mustErrorIs(t, err, logistic.ErrResource)
		} else {
			mustErrorIs(t, err, logistic.ErrBadShape)
		}
	})
}

// TestLegacyScaleThreshold anchors the caller-side transformation used by the dispatch example.
// The legacy threshold is inclusive, unlike an exact-zero variance policy; novel constant-column
// values remain zero, and only nonconstant columns are clipped in the original fitted basis.
func TestLegacyScaleThreshold(t *testing.T) {
	const boundary = 1e-12
	for _, scale := range []float64{0, math.Nextafter(boundary, 0), boundary} {
		mustClose(t, legacyFeature(100, 4, scale), 0, 0, "legacy near-constant mask")
	}
	above := math.Nextafter(boundary, math.Inf(1))
	mustClose(t, legacyFeature(2*above, 0, above), 2, 0, "scale immediately above boundary")
	mustClose(t, legacyFeature(100, 4, above), 5, 0, "positive clipping")
	mustClose(t, legacyFeature(-100, 4, above), -5, 0, "negative clipping")
	mustClose(t, legacyFeature(8, 4, 2), 2, 0, "ordinary population scale")
}

// TestReplicatedSamplePriorMass protects the joint scaling law of real rows and prior mass.
// Repeating all rows r times and multiplying a by r preserves the objective and its minimizer;
// leaving a unchanged is a different statistical experiment, not an invariant.
func TestReplicatedSamplePriorMass(t *testing.T) {
	ctx := context.Background()
	const copies = 3
	data := logistic.Data{
		Rows: 8, Cols: 2,
		X: []float64{-1.2, 0.4, -0.9, 0.8, -0.4, -0.2, -0.1, 0.6, 0.2, -0.8, 0.5, 0.3, 0.9, -0.4, 1.3, 0.1},
		Y: []uint8{0, 0, 1, 0, 0, 1, 1, 1},
	}
	plan := logistic.Plan{L2: 0.23, BalancedPriorMass: 0.75}
	original, err := logistic.Fit(ctx, data, plan)
	if err != nil {
		t.Fatal(err)
	}
	// Preserve row order within every copy and scale only the prior mass, not L2.
	repeated := logistic.Data{Rows: copies * data.Rows, Cols: data.Cols,
		X: make([]float64, 0, copies*len(data.X)), Y: make([]uint8, 0, copies*len(data.Y))}
	for i := 0; i < copies; i++ {
		repeated.X = append(repeated.X, data.X...)
		repeated.Y = append(repeated.Y, data.Y...)
	}
	plan.BalancedPriorMass *= copies
	duplicate, err := logistic.Fit(ctx, repeated, plan)
	if err != nil {
		t.Fatal(err)
	}
	// Both solves use an absolute gradient tolerance rather than exact real arithmetic.
	// The slopes have curvature >= L2; the moderate feature basis also anchors b.
	a, b := mustWeights(t, original.Model), mustWeights(t, duplicate.Model)
	for j := range a {
		mustClose(t, b[j], a[j], 2e-7, "replication coefficient")
	}
	mustClose(t, duplicate.Objective, original.Objective, 2e-14, "replication objective")
	// Replication alone also holds for an erroneous n+a denominator; verify the absolute law.
	ref, _, _ := referenceEvaluate(data, logistic.Plan{L2: plan.L2, BalancedPriorMass: plan.BalancedPriorMass / copies}, a)
	mustClose(t, original.Objective, ref/float64(data.Rows), 3e-14, "real-row normalization")
	mustEqualInt(t, duplicate.Positives, copies*original.Positives, "replicated positives")
	mustEqualInt(t, duplicate.Rows, copies*original.Rows, "replicated rows")
	mustEqualBool(t, duplicate.StrictlySeparatedAtFit, original.StrictlySeparatedAtFit, "replicated margins")
	for i := 0; i < data.Rows; i++ {
		row := data.X[i*data.Cols : (i+1)*data.Cols]
		p, err := original.Model.PredictProbability(ctx, row)
		if err != nil {
			t.Fatal(err)
		}
		q, err := duplicate.Model.PredictProbability(ctx, row)
		if err != nil {
			t.Fatal(err)
		}
		mustClose(t, q, p, 1e-7, "replicated probability")
	}
}
