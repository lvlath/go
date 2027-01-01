// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds_test measures complete public clock evidence estimation.
// Benchmarks validate every fixture and keep preparation outside the measured interval.
package clockbounds_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/timeseries/clockbounds"
)

// benchmarkResult retains the most recent owning artifact across iterations.
// It is written only by sequential benchmark runs, never by parallel workers.
var benchmarkResult *clockbounds.Result

// BenchmarkEstimate measures both complete scans, wide arithmetic and publication.
// The three sizes cover small, working and maximal cohorts, each with no rejections,
// exactly 50% age/RTT rejections, a conflict in the final accepted row, or a 93-bit product.
// No input creation, formatting or correctness-oracle work occurs in the timed loop.
func BenchmarkEstimate(b *testing.B) {
	for _, n := range []int{16, 1024, clockbounds.MaxProbes} {
		for _, regime := range []struct {
			name         string
			halfRejected bool
			lastConflict bool
			wide         bool
		}{
			{"all_used", false, false, false},
			{"half_rejected", true, false, false},
			{"conflict_last", false, true, false},
			{"wide_product", false, false, true},
		} {
			b.Run(fmt.Sprintf("n%d/%s", n, regime.name), func(b *testing.B) {
				// Verify the actual generated length, status, endpoints, witnesses and counts.
				var rows []clockbounds.Probe
				var opts clockbounds.Options
				var want clockbounds.Result
				// Use the maximal arithmetic fixture only for the wide-product regime.
				if regime.wide {
					rows, opts, want = wideBenchmarkFixture(n)
				} else {
					rows, opts, want = benchmarkFixture(n, regime.halfRejected, regime.lastConflict)
				}
				ctx := context.Background()
				got, err := clockbounds.Estimate(ctx, rows, opts)
				if len(rows) != n || err != nil || got == nil || *got != want {
					b.Fatalf("fixture length=%d result=%+v error=%v want=%+v", len(rows), got, err, want)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					// Measure the canonical operation, preserving the owning result.
					benchmarkResult, err = clockbounds.Estimate(ctx, rows, opts)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
