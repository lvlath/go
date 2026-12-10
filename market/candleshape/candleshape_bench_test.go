// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test measures numerical and input-layout regimes independently.
// This file excludes fixture construction from the timer and reports allocation counts.

package candleshape_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/market/candleshape"
)

// BenchmarkDescribe measures direct and exact-fallback scalar regimes separately.
// Each immutable bar is selected before timing; the call itself is the only measured work.
func BenchmarkDescribe(b *testing.B) {
	for _, tc := range []struct {
		name string
		bar  candleshape.Bar
	}{
		{"Ordinary", candleshape.Bar{Open: 67123.25, High: 67200.5, Low: 67000, Close: 67180.75}},
		{"OppositeExtremes", candleshape.Bar{Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64}},
		{"InexactNormal", candleshape.Bar{Open: -1, High: 1, Low: -1, Close: math.Ldexp(1, -53)}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := candleshape.Describe(tc.bar); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkSeries measures one complete detached batch with ordinary or mixed price scales.
// The mixed fixture has 128 opposite-extreme bars in a 1024-slot grid.
func BenchmarkSeries(b *testing.B) {
	const n = 1024
	ordinary := make([]candleshape.Bar, n)
	for i := range ordinary {
		base := 67000 + float64(i)*.25
		ordinary[i] = candleshape.Bar{Open: base, High: base + 4, Low: base - 2, Close: base + 1}
	}
	mixed := append([]candleshape.Bar(nil), ordinary...)
	for i := 0; i < n; i += 8 {
		mixed[i] = candleshape.Bar{Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64}
	}
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		bars []candleshape.Bar
	}{{"Ordinary1024", ordinary}, {"Mixed1024", mixed}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := candleshape.Series(ctx, tc.bars, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// retainedResult represents a consumer that keeps the returned batch header after a call.
// Only the result benchmark writes it, so the measured heap header is not optimized away.
var retainedResult *candleshape.Result

// BenchmarkColumnFacades compares direct column input and the object facade on ordinary prices.
// Columns and masks are prepared before timing; no row-transposition or setup is measured.
func BenchmarkColumnFacades(b *testing.B) {
	const n = 1024
	bars := make([]candleshape.Bar, n)
	mask := make([]bool, n)
	for i := range bars {
		base := 67000 + float64(i)*.25
		bars[i] = candleshape.Bar{Open: base, High: base + 4, Low: base - 2, Close: base + 1}
		mask[i] = i%4 != 0 // A reproducible 25 percent source-gap regime.
	}
	o, h, l, c := priceColumns(bars)
	ctx := context.Background()
	b.Run("SeriesOHLC1024", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := candleshape.SeriesOHLC(ctx, o, h, l, c, nil); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("SeriesOHLCMasked1024", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := candleshape.SeriesOHLC(ctx, o, h, l, c, mask); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("AnalyzeOHLCRetained1024", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			result, err := candleshape.AnalyzeOHLC(ctx, o, h, l, c, nil)
			if err != nil {
				b.Fatal(err)
			}
			retainedResult = result // Measure an escaping result header, as in a retained feature store.
		}
		b.StopTimer()
		retainedResult = nil // Do not retain a benchmark artifact after the run.
	})
}
