// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test benchmarks admitted dense and sparse paired workloads.
// Input generation is outside the timer; allocations include all published artifacts.
package forecastscore_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// BenchmarkScoreBinary measures the full public operation for both mask and numeric regimes.
// The subnormal regime includes positive outcomes so residuals can still be wide.
func BenchmarkScoreBinary(b *testing.B) {
	for _, n := range []int{1000, 100000} {
		for _, bins := range []int{1, 10, forecastscore.MaxBins} {
			for _, sparse := range []bool{false, true} {
				for _, subnormal := range []bool{false, true} {
					b.Run(fmt.Sprintf("n=%d/bins=%d/sparse=%t/subnormal=%t", n, bins, sparse, subnormal), func(b *testing.B) {
						rows := make([]forecastscore.BinaryRow, n)
						for i := range rows {
							p, q := float64(i%1024)/1024, float64((i*7)%1024)/1024
							if subnormal {
								p = math.Float64frombits(uint64(i%1024 + 1))
								q = math.Float64frombits(uint64((i*7)%1024 + 1))
							}
							r := fullRow(p, q, i%7 == 0)
							if sparse && i%10 != 0 {
								r.BaselineValid = false
								r.Baseline = math.NaN()
							}
							rows[i] = r
						}
						ctx := context.Background()
						want := n
						if sparse {
							want = n / 10
						}
						check, err := forecastscore.ScoreBinary(ctx, rows, bins)
						if err != nil || check.Paired != want {
							b.Fatalf("setup: paired=%d err=%v", check.Paired, err)
						}
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							if _, err := forecastscore.ScoreBinary(ctx, rows, bins); err != nil {
								b.Fatal(err)
							}
						}
					})
				}
			}
		}
	}
}

// BenchmarkScoreBinaryLateValidationError isolates the complete preflight on a late invalid row.
// No result or histogram allocation should be needed before the error is discovered.
func BenchmarkScoreBinaryLateValidationError(b *testing.B) {
	for _, n := range []int{1000, 100000} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			rows := make([]forecastscore.BinaryRow, n)
			for i := range rows {
				rows[i] = fullRow(.25, .125, false)
			}
			rows[n-1].Model = math.NaN()
			rows[n-1].EventValid = false
			ctx := context.Background()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := forecastscore.ScoreBinary(ctx, rows, 10); !errors.Is(err, forecastscore.ErrNaNInf) {
					b.Fatal(err)
				}
			}
		})
	}
}
