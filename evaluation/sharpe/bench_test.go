// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test measures admitted batch workloads and exact finalization.
// Fixture generation, oracle verification and formatting stay outside timed loops.
package sharpe_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/evaluation/sharpe"
)

// BenchmarkCompute measures annualized sample Sharpe across three input sizes.
// The same dyadic fixture and options make baseline comparisons meaningful.
func BenchmarkCompute(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			r, rf := fixture(n)
			ctx := context.Background()
			o := sharpe.Options{DDOF: 1, PeriodsPerYear: 252}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := sharpe.Compute(ctx, r, rf, o); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkComputeShortWindow measures report finalization for twelve monthly observations.
// A separate short-window regime exposes arithmetic overhead hidden by long scans.
func BenchmarkComputeShortWindow(b *testing.B) {
	r, rf := fixture(12)
	ctx := context.Background()
	opts := sharpe.Options{DDOF: sharpe.DDOFSample, PeriodsPerYear: 12}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := sharpe.Compute(ctx, r, rf, opts)
		if err != nil || result == nil || !result.AnnualizedValid {
			b.Fatalf("unexpected result=%+v error=%v", result, err)
		}
	}
}
