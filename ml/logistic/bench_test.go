// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic_test

import (
	"context"
	"fmt"
	"github.com/lvlath/go/ml/logistic"
	"math"
	"testing"
)

func BenchmarkFit(b *testing.B) {
	for _, s := range [][2]int{{365, 5}, {10000, 7}, {4096, 128}} {
		b.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(b *testing.B) {
			d := logistic.Data{Rows: s[0], Cols: s[1], X: make([]float64, s[0]*s[1]), Y: make([]uint8, s[0])}
			for i := range d.Y {
				if i%3 == 0 {
					d.Y[i] = 1
				}
				for j := 0; j < d.Cols; j++ {
					d.X[i*d.Cols+j] = math.Sin(float64((i + 1) * (j + 1)))
				}
			}
			p := logistic.Plan{L2: 1, BalancedPriorMass: 1}
			ctx := context.Background()
			r, e := logistic.Fit(ctx, d, p)
			if e != nil {
				b.Fatal(e)
			}
			b.ReportAllocs()
			b.ResetTimer()
			total := 0
			for i := 0; i < b.N; i++ {
				r, e = logistic.Fit(ctx, d, p)
				if e != nil {
					b.Fatal(e)
				}
				total += r.Evaluations
			}
			b.ReportMetric(float64(total)/float64(b.N), "evaluations/op")
			b.ReportMetric(r.GradientInf, "gradient_inf")
		})
	}
}
