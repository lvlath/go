// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor_test measures batch throughput in two monetary regimes.
// This file separates fixture construction from the measured Compute boundary.
// AI-Hints: fixture construction and validation must not enter the timed loop.
package profitfactor_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/profitfactor"
)

// BenchmarkCompute measures ordinary signed monetary data and wide exact totals.
// It exposes the per-trade cost of the same kernel at three journal sizes.
// Implementation:
//   - Stage 1: construct exact-length deterministic inputs for each regime.
//   - Stage 2: admit and check a complete valid report before resetting the timer.
//   - Stage 3: measure only Compute with minimal error checking and allocation reporting.
//
// Complexity:
//   - Time O(n) per call, bounded kernel workspace; fixture allocation is outside timing.
//
// AI-Hints:
//   - Do not benchmark a canceled context or exclude exact output formatting from Compute.
func BenchmarkCompute(b *testing.B) {
	for _, regime := range []struct {
		name    string
		pattern []int64
	}{
		{"mixed_cents", []int64{2500, -1000, 0, 1500, -500}},
		{"wide_units", []int64{math.MaxInt64, math.MinInt64, 0, math.MaxInt64, math.MinInt64}},
	} {
		for _, n := range []int{1_000, 100_000, 1_000_000} {
			b.Run(fmt.Sprintf("%s/n=%d", regime.name, n), func(b *testing.B) {
				input := repeatTrades(n, regime.pattern)
				ctx := context.Background()
				result, err := profitfactor.Compute(ctx, input)
				if err != nil || result == nil || !result.Valid || result.Wins+result.Losses+result.Flat != n {
					b.Fatalf("invalid benchmark setup: %+v, %v", result, err)
				}
				// Report bytes processed as input storage, not allocated workspace.
				b.ReportAllocs()
				b.SetBytes(int64(n) * 8)
				b.ResetTimer() // All setup and validation are outside the measured loop.
				for i := 0; i < b.N; i++ {
					if _, err := profitfactor.Compute(ctx, input); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
