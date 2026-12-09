// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test measures the canonical full-result batch and mixed-exponent workload.
// Setup and fixture generation are intentionally outside the measured calls.
package bbands_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/indicators/bbands"
)

// BenchmarkCompute measures full aligned batch output over reproducible binary
// tick prices. The matrix exposes the O(nP) window cost and O(n) result cost.
// Inputs are created outside the timer; every measured call must succeed.
func BenchmarkCompute(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{1000, 100000, 1000000} {
		for _, p := range []int{14, 64, 512} {
			b.Run(fmt.Sprintf("n=%d/P=%d", n, p), func(b *testing.B) {
				x := quotes(n)
				o := bbands.Options{Period: p, DDOF: 0, Multiplier: 2}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := bbands.Compute(ctx, x, o); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkComputeWide measures the same contract on mixed exponent inputs
// that require the full exact lattice. It is not a claim of O(n) rolling cost.
func BenchmarkComputeWide(b *testing.B) {
	x := quotes(1000)
	for i := 0; i < len(x); i += 13 {
		x[i] = 1e-200
	}
	o := bbands.Options{Period: 14, Multiplier: 2}
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := bbands.Compute(ctx, x, o); err != nil {
			b.Fatal(err)
		}
	}
}
