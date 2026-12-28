// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic_test

import (
	"context"
	"errors"
	"github.com/lvlath/go/ml/logistic"
	"math"
	"testing"
)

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
func TestSeparatedSlope(t *testing.T) {
	d := logistic.Data{Rows: 2, Cols: 1, X: []float64{-1, 1}, Y: []uint8{0, 1}}
	lo, hi := 0., 1.
	for hi-lo > 1e-13 {
		m := (lo + hi) / 2
		if m < 1/(1+math.Exp(m)) {
			lo = m
		} else {
			hi = m
		}
	}
	for _, sign := range []float64{1, -1} {
		r, e := logistic.Fit(context.Background(), d, logistic.Plan{L2: 1})
		if e != nil {
			t.Fatal(e)
		}
		w, e := r.Model.Coefficients()
		if e != nil || math.Abs(w[0]) > 2e-8 || math.Abs(w[1]-sign*(lo+hi)/2) > 2e-8 || !r.StrictlySeparatedAtFit {
			t.Fatalf("%v %v", w, e)
		}
		w[1] = 99
		p, e := r.Model.Predict(context.Background(), []float64{1})
		if e != nil || math.Abs(p.Logit-sign*(lo+hi)/2) > 2e-8 {
			t.Fatalf("%+v %v", p, e)
		}
		d.Y[0], d.Y[1] = d.Y[1], d.Y[0]
	}
}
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
