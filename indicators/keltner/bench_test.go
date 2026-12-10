// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test measures full batch composition on deterministic histories.
// Input construction is outside the timed region; no dependency work is bypassed.
package keltner_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// BenchmarkCompute measures complete EMA/ATR composition and detached publication
// at three history sizes and three smoothing periods, including long warmup.
//
// Implementation:
//   - Stage 1: Build a deterministic gap-bearing fixture and explicit SMA policy.
//   - Stage 2: Reset the timer after setup and call only the public batch API.
//   - Stage 3: Reject any failed computation and report allocations per operation.
//
// Complexity: O(n) time and O(n) allocated channels per operation; varying P
// checks that the compositor does not allocate a period-sized workspace.
// AI-Hints: do not include fixture construction or rational oracle work in timing.
func BenchmarkCompute(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		for _, p := range []int{14, 64, 512} {
			b.Run(fmt.Sprintf("n%d/p%d", n, p), func(b *testing.B) {
				h, l, c := fixture(n) // Prepare identical input shape before timing.
				o := options(p, p, ema.SeedSMA)
				ctx := context.Background()
				b.ReportAllocs() // Include the owning result and dependency allocation costs.
				b.ResetTimer()   // Exclude setup from the measured call.
				for i := 0; i < b.N; i++ {
					if _, e := keltner.Compute(ctx, h, l, c, o); e != nil {
						b.Fatal(e)
					}
				}
			})
		}
	}
}
