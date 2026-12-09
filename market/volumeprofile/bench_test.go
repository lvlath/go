// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test separates input throughput from sparse VA expansion.
// Setup is outside the timer; no data generation or formatting is timed.
package volumeprofile_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/volumeprofile"
)

// BenchmarkCompute_Dense varies execution count and bin count independently.
// Setup and correctness admission are outside the measured Compute loop.
func BenchmarkCompute_Dense(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		for _, bins := range []int{16, 1024, 65536} {
			b.Run(fmt.Sprintf("n=%d/B=%d", n, bins), func(b *testing.B) {
				opts := optsFor(bins, 7000)
				trades := denseTrades(n, bins, 0, 1)
				benchmarkCompute(b, trades, opts)
			})
		}
	}
}

// BenchmarkCompute_SparseVA measures deterministic full-coverage traversal across empty neighbors.
// Two distant nonzero bins isolate the cost of a long contiguous expansion.
func BenchmarkCompute_SparseVA(b *testing.B) {
	for _, bins := range []int{16, 1024, 65536} {
		b.Run(fmt.Sprintf("B=%d", bins), func(b *testing.B) {
			// POC at the right edge forces traversal through B-2 empty bins.
			trades := []volumeprofile.Trade{{PriceTick: 0, VolumeLots: 1}, {PriceTick: int64(bins - 1), VolumeLots: 2}}
			benchmarkCompute(b, trades, optsFor(bins, 10000))
		})
	}
}

// benchmarkCompute measures the full canonical operation after checking the fixture.
// ReportAllocs includes detached output allocation but excludes fixture generation and formatting.
func benchmarkCompute(b *testing.B, trades []volumeprofile.Trade, opts volumeprofile.Options) {
	ctx := context.Background()
	if r, err := volumeprofile.Compute(ctx, trades, opts); err != nil || !r.Valid {
		b.Fatalf("invalid benchmark setup: result=%v error=%v", r, err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := volumeprofile.Compute(ctx, trades, opts); err != nil {
			b.Fatal(err)
		}
	}
}
