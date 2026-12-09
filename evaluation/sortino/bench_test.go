// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test measures end-to-end admission and exact dyadic accumulation.
// Fixture construction is outside the measured region; see test_helper_test.go.
package sortino_test

import (
	"fmt"
	"math"
	"testing"
)

// BenchmarkCompute contrasts ordinary matched MAR with full-width excess arithmetic.
// Sizes expose scaling and bounded workspace, not an isolated arithmetic microbenchmark.
func BenchmarkCompute(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		b.Run(fmt.Sprintf("MixedMAR/n=%d", n), func(b *testing.B) {
			r, target := fixture(n)
			benchmarkCompute(b, r, target, 252)
		})
	}
	b.Run("WideExactExcess/n=1000", func(b *testing.B) {
		r, target := fixture(1000)
		for i := 0; i < len(r); i += 4 {
			r[i], target[i] = math.MaxFloat64, -math.MaxFloat64
			r[i+1], target[i+1] = -math.MaxFloat64, math.MaxFloat64
			r[i+2], target[i+2] = -math.MaxFloat64, math.SmallestNonzeroFloat64
			r[i+3], target[i+3] = math.MaxFloat64, -1
		}
		benchmarkCompute(b, r, target, 252)
	})
}
