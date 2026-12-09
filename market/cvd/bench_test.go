// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File bench_test.go measures end-to-end batch computation, including output allocation.
// AI-Hints: Build fixtures before ResetTimer; do not benchmark a rejected policy path.

package cvd_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/cvd"
)

// BenchmarkCompute measures mixed known/unknown flow over short and full-length segments.
// The names encode record count and reset interval, permitting direct baseline comparisons.
// Complexity: each timed call is O(n) time, O(n) result storage and O(1) auxiliary state.
func BenchmarkCompute(b *testing.B) {
	const shortReset = 64
	for _, n := range []int{1000, 100000, 1000000} {
		for _, interval := range []int{shortReset, n} {
			b.Run(fmt.Sprintf("n=%d/reset=%d", n, interval), func(b *testing.B) {
				// Setup mixed-side input and true reset origins outside the measured loop.
				ts, r := fixture(n, interval)
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := cvd.Compute(ctx, ts, r, track); err != nil {
						b.Fatal(err) // A failed call does not measure successful batch throughput.
					}
				}
			})
		}
	}
}

// BenchmarkComputeStrict measures a known-only tape through the strict policy facade.
// The input alternates Buy and Sell with varied quantities and has one genuine reset origin.
// Complexity: each timed call includes all five result allocations and O(n) kernel work.
func BenchmarkComputeStrict(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		b.Run(fmt.Sprintf("known/n=%d", n), func(b *testing.B) {
			// Convert the fixture to known-only flow before timing; strict mode never rejects it.
			trades, reset := fixture(n, n)
			for i := range trades {
				trades[i].Side = cvd.Buy
				if i%2 != 0 {
					trades[i].Side = cvd.Sell
				}
			}
			ctx := context.Background()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := cvd.ComputeStrict(ctx, trades, reset, cvd.ExchangeAggressor); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
