// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman_test protects the public facade and bounded native-size admission.
// Every witness uses the exported API; no private helper is exposed for tests.
package kalman_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
)

// TestScalarFacades compares all result fields, including signed zero, against
// the canonical path over alternating observed and prediction-only frames.
func TestScalarFacades(t *testing.T) {
	ctx := context.Background()
	mean := math.Copysign(0, -1)
	state, err := kalman.StartScalar(ctx, -1, mean, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	control := start(t, -1, []float64{mean}, []float64{0.5})
	sameState(t, state, control)
	for i := int64(0); i < 24; i++ {
		f := kalman.ScalarFrame{Index: i, F: 0.9, Shift: 0.125, NoiseFactor: 0.2, H: -0.5, R: 0.75, Z: float64(i%5 - 2), Valid: i%3 != 0}
		r, e := kalman.StepScalar(ctx, state, f)
		if e != nil {
			t.Fatal(e)
		}
		// Explicit construction is independent of the scalar facade adapter.
		want := step(t, control, kalman.Frame{Index: i, F: []float64{f.F}, Shift: []float64{f.Shift}, NoiseFactor: []float64{f.NoiseFactor}, H: []float64{f.H}, R: []float64{f.R}, Z: []float64{f.Z}, Valid: []bool{f.Valid}})
		sameResult(t, r, want)
		// The compatibility spelling must preserve type identity, not just field shape.
		var compatible *kalman.Result = r
		if compatible.IsNil() || compatible.Updated != f.Valid {
			t.Fatal("result alias or observation contract")
		}
		state, control = posterior(t, r), posterior(t, want)
	}
}

// TestScalarFacadeFailures verifies that the convenience path cannot bypass
// the full frame admission or weaken error precedence and atomicity.
func TestScalarFacadeFailures(t *testing.T) {
	ctx := context.Background()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		ctx      context.Context
		variance float64
		want     error
	}{
		{nil, 0, kalman.ErrNilContext},
		{cancelled, 0, context.Canceled},
		{ctx, math.Inf(1), kalman.ErrNaNInf},
		{ctx, 0, kalman.ErrCovariance},
	} {
		s, err := kalman.StartScalar(tc.ctx, 0, 0, tc.variance)
		mustErrorIs(t, err, tc.want)
		if s != nil {
			t.Fatal("partial scalar initialization")
		}
	}
	s := start(t, 0, []float64{0}, []float64{1})
	multi := start(t, 0, []float64{0, 0}, diagonal(2, 1))
	for _, tc := range []struct {
		ctx   context.Context
		state *kalman.State
		frame kalman.ScalarFrame
		want  error
	}{
		{nil, nil, kalman.ScalarFrame{}, kalman.ErrNilContext},
		{cancelled, nil, kalman.ScalarFrame{}, context.Canceled},
		{ctx, nil, kalman.ScalarFrame{}, kalman.ErrNilState},
		{ctx, s, kalman.ScalarFrame{Index: 0, Z: math.NaN()}, kalman.ErrSequence},
		{ctx, multi, kalman.ScalarFrame{Index: 1, Z: math.NaN()}, kalman.ErrBadShape},
		{ctx, s, kalman.ScalarFrame{Index: 1, F: 1, R: 1, Z: math.NaN()}, kalman.ErrNaNInf},
		{ctx, s, kalman.ScalarFrame{Index: 1, F: 1}, kalman.ErrCovariance},
	} {
		r, err := kalman.StepScalar(tc.ctx, tc.state, tc.frame)
		mustErrorIs(t, err, tc.want)
		if r != nil {
			t.Fatal("partial scalar result")
		}
	}
	sameState(t, s, start(t, 0, []float64{0}, []float64{1}))
}

// TestNativeBudgetBoundary exercises both dimension maxima and the admission
// limit from the public boundary, including the prediction-only path on 32-bit Go.
func TestNativeBudgetBoundary(t *testing.T) {
	const d, p = kalman.MaxStateDim, kalman.MaxObsDim
	s := start(t, -1, make([]float64, d), diagonal(d, 1))
	for _, k := range []int{0, p / 2, p} {
		f := denseFrame(0, d, p, k)
		r := step(t, s, f)
		cp := snapshot(t, posterior(t, r))
		if cp.Index != 0 || len(cp.Mean) != d || len(cp.Covariance) != d*d || len(r.Observed) != k || r.Updated != (k != 0) {
			t.Fatal("maximum dimensions changed")
		}
		for i := range cp.Mean {
			if !(cp.Covariance[i*d+i] > 0) {
				t.Fatal("nonpositive covariance diagonal")
			}
			for j := 0; j < i; j++ {
				if math.Float64bits(cp.Covariance[i*d+j]) != math.Float64bits(cp.Covariance[j*d+i]) {
					t.Fatal("covariance not mirrored")
				}
			}
		}
	}
	ctx := context.Background()
	r, err := kalman.Step(ctx, s, kalman.Frame{Index: 0, Z: make([]float64, p+1)})
	mustErrorIs(t, err, kalman.ErrResource)
	if r != nil {
		t.Fatal("partial dimension failure")
	}
	bad, err := kalman.Start(ctx, kalman.Initial{Mean: make([]float64, d+1)})
	mustErrorIs(t, err, kalman.ErrResource)
	if bad != nil {
		t.Fatal("partial dimension failure")
	}
}
