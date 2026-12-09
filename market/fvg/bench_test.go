// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test measures validation, exact comparison and result allocation together.
// Fixtures and expected event counts are established before the measured loop.
// AI-Hints: do not preallocate dense result capacity for a no-event workload.
package fvg_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/fvg"
)

// BenchmarkDetect compares empty, dense and rounded-equality rejection regimes.
// The boundary fixture repeatedly reaches the exact comparator without allocating events.
// Setup, fixture checks and result-shape verification remain outside the timed loop.
func BenchmarkDetect(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		for _, regime := range []string{benchmarkNone, benchmarkDense, benchmarkBoundary} {
			b.Run(fmt.Sprintf("%s/%d", regime, n), func(b *testing.B) {
				// Validate the intended regime once before measuring the public API.
				p, opts, count := benchmarkPrices(n, regime)
				ctx := context.Background()
				got, err := fvg.Detect(ctx, p, p, opts)
				if err != nil || len(got) != count || got == nil {
					b.Fatalf("fixture=%s bars=%d events=%d want=%d error=%v", regime, n, len(got), count, err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := fvg.Detect(ctx, p, p, opts); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkDetectFacades compares canonical and wrapped output publication.
// Interleaved increasing/decreasing regimes generate both directions; the directional
// wrapper additionally compacts and detaches a proper subset, while Result adds metadata.
func BenchmarkDetectFacades(b *testing.B) {
	const n = 100000
	// Interleaved rising and falling point ranges create equal bullish and bearish candidate counts.
	p := mixedBenchmarkPrices(n)
	ctx := context.Background()
	opts := fvg.Options{}
	canonical, err := fvg.Detect(ctx, p, p, opts)
	if err != nil || len(canonical) != n-2 {
		b.Fatalf("mixed fixture events=%d error=%v", len(canonical), err)
	}
	for _, projection := range directionalFacades() {
		projected, err := projection.detect(ctx, p, p, opts)
		if err != nil || len(projected) != (n-2)/2 {
			b.Fatalf("mixed direction=%d events=%d error=%v", projection.direction, len(projected), err)
		}
	}
	b.Run("canonical", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := fvg.Detect(ctx, p, p, opts); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("result", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := fvg.DetectResult(ctx, p, p, opts); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("bearish-projection", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := fvg.DetectBearish(ctx, p, p, opts); err != nil {
				b.Fatal(err)
			}
		}
	})
}
