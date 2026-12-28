// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic_test

import (
	"context"
	"github.com/lvlath/go/ml/logistic"
	"math"
	"testing"
)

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
