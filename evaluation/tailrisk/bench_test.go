// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test measures complete empirical computations by input shape.
// This file keeps data construction and shape validation outside the benchmark timer.
package tailrisk_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// BenchmarkCompute measures the canonical end-to-end call for sorted, reversed,
// equal and sparse-outlier cohorts at two explicitly defined tail masses.
// The measured path includes both workspace allocations, copying, ordering,
// exact accumulation, rounding and evidence formatting, but not fixture setup.
func BenchmarkCompute(b *testing.B) {
	for _, n := range []int{128, 10000, 1000000} {
		for _, profile := range []string{"ascending", "descending", "equal", "outliers"} {
			for _, den := range []uint32{20, 1000} {
				b.Run(fmt.Sprintf("%d/%s/tail1-%d", n, profile, den), func(b *testing.B) {
					// Prepare one immutable cohort and a rational confidence, not tail probability.
					x := benchmarkLosses(n, profile)
					l := tailrisk.Level{Numerator: den - 1, Denominator: den}
					ctx := context.Background()
					// Verify the fixture and report once before measuring the same full operation.
					verifyBenchmark(b, x, profile, l)
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						r, err := tailrisk.Compute(ctx, x, l)
						if err != nil || !r.Defined || r.N != n {
							b.Fatal(r, err) // Never benchmark a rejected or undefined computation.
						}
					}
				})
			}
		}
	}
}
