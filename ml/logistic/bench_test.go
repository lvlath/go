// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic_test measures fixed, shape-driven training and inference workloads.
// Dataset construction, initial validation and outcome checks are outside the timed region.
package logistic_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/ml/logistic"
)

// BenchmarkFit measures full validated training on the three supported workload regimes.
// A verified preflight ensures the measured calls do not benchmark rejection or setup.
// The loop aggregates actual solver callbacks and min/max final gradient norms for each run.
func BenchmarkFit(b *testing.B) {
	for _, s := range [][2]int{{365, 5}, {10000, 7}, {4096, 128}} {
		b.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(b *testing.B) {
			d := benchmarkData(s[0], s[1])
			p := logistic.Plan{L2: 1, BalancedPriorMass: 1}
			ctx := context.Background()
			r, err := logistic.Fit(ctx, d, p)
			if err != nil || r == nil || r.Model == nil || r.Rows != d.Rows || r.GradientInf > 1e-8 || r.Evaluations < 1 {
				b.Fatalf("preflight fit: %v %v", r, err)
			}
			wantObjective, wantEvaluations := r.Objective, r.Evaluations
			var total int64
			minimum, maximum := math.Inf(1), 0.0
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				r, err = logistic.Fit(ctx, d, p)
				if err != nil {
					b.Fatal(err)
				}
				// Only scalar accounting in addition to the measured call; no per-iteration formatting or allocation.
				total += int64(r.Evaluations)
				minimum = math.Min(minimum, r.GradientInf)
				maximum = math.Max(maximum, r.GradientInf)
			}
			b.StopTimer()
			if r.Objective != wantObjective || r.Evaluations != wantEvaluations || minimum != maximum || maximum > 1e-8 {
				b.Fatal("deterministic benchmark fixture changed outcome")
			}
			b.ReportMetric(float64(total)/float64(b.N), "evaluations/op")
			b.ReportMetric(minimum*1e9, "gradient_inf_min_x1e9")
			b.ReportMetric(maximum*1e9, "gradient_inf_max_x1e9")
		})
	}
}

// BenchmarkPredict isolates one validated inference call on a frozen narrow or wide model.
// The fit, row preparation and reference prediction occur before the timer; B/op and allocs/op
// include only the prediction call and its returned artifact, not training workspace.
func BenchmarkPredict(b *testing.B) {
	for _, cols := range []int{7, 128} {
		b.Run(fmt.Sprintf("cols_%d", cols), func(b *testing.B) {
			d := benchmarkData(365, cols)
			ctx := context.Background()
			fit, err := logistic.Fit(ctx, d, logistic.Plan{L2: 1, BalancedPriorMass: 1})
			if err != nil || fit == nil || fit.Model == nil {
				b.Fatalf("preflight fit: %v %v", fit, err)
			}
			row := append([]float64(nil), d.X[cols:2*cols]...)
			want, err := fit.Model.Predict(ctx, row)
			if err != nil || want == nil || math.IsNaN(want.Probability) || want.Probability < 0 || want.Probability > 1 {
				b.Fatalf("preflight predict: %v %v", want, err)
			}
			var got *logistic.PredictionResult
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				got, err = fit.Model.Predict(ctx, row)
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			if got == nil || *got != *want {
				b.Fatal("prediction changed under frozen model")
			}
		})
	}
}
