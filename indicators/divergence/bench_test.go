// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence_test measures preparation and canonical matching separately.
// Shapes count the combined price and feature input; no rejected rows shrink a fixture.
package divergence_test

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/timeseries/pivots"
)

type benchRegime string

const (
	benchSparse      benchRegime = "sparse_confirmations"
	benchGrouped     benchRegime = "frequent_grouped_confirmations"
	benchDense       benchRegime = "dense_matches"
	benchNone        benchRegime = "no_matches"
	benchSmall                   = 512
	benchMedium                  = 16_384
	benchLarge                   = 262_144
	benchSparseRatio             = 16
	benchGroupSize               = 4
	benchStride                  = 4
)

// benchInput constructs exactly n valid records across both streams for a named regime.
// Sparse features are available for one price in fifteen; grouped confirmations alternate
// kinds and share delivery coordinates; dense confirms every price; none uses opposite kinds.
// Time O(n), Space O(n); this setup is measured separately from Match.
func benchInput(n int, regime benchRegime) (p, f []divergence.Point, o divergence.Options) {
	featureCount := n / 2
	if regime == benchSparse {
		featureCount = n / benchSparseRatio
	}
	p = make([]divergence.Point, n-featureCount)
	f = make([]divergence.Point, featureCount)
	for i := range p {
		j := int64(benchStride*i + 2)
		k := pivots.Peak
		delivery := j + 2
		if regime == benchGrouped {
			if i%2 != 0 {
				k = pivots.Trough
			}
			delivery = int64(benchStride*(i/benchGroupSize*benchGroupSize+benchGroupSize-1) + 4)
		}
		p[i] = point(k, j, j+1, delivery, float64(i))
	}
	for i := range f {
		pricePos := i
		if regime == benchSparse {
			pricePos = i * (benchSparseRatio - 1)
		}
		anchor := p[pricePos]
		kind := anchor.Pivot.Kind
		if regime == benchNone {
			kind = pivots.Trough
		}
		j := anchor.Pivot.Index - 1
		f[i] = point(kind, j, j+1, anchor.AvailableAt, -float64(i))
	}
	o = divergence.Options{MaxLag: 1, MaxSpan: 64, MaxPoints: n}
	return p, f, o
}

// BenchmarkMatch measures admission, cursor computation and detached result allocation.
// Input generation and correctness checks are outside the measured region.
func BenchmarkMatch(b *testing.B) {
	for _, n := range []int{benchSmall, benchMedium, benchLarge} {
		for _, regime := range []benchRegime{benchSparse, benchGrouped, benchDense, benchNone} {
			b.Run(fmt.Sprintf("%s/%d_total", regime, n), func(b *testing.B) {
				p, f, o := benchInput(n, regime)
				ctx := context.Background()
				check, err := divergence.Match(ctx, p, f, o)
				want := len(f)
				if regime == benchNone {
					want = 0
				}
				if err != nil || check.IsNil() || len(check.Pairs) != want || len(check.Pairs)+check.Unmatched != len(p) {
					b.Fatalf("invalid fixture: %v", err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := divergence.Match(ctx, p, f, o); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkBuildInput measures only fixture preparation, without invoking Match.
// The shape check and KeepAlive prevent an unused-output benchmark.
func BenchmarkBuildInput(b *testing.B) {
	for _, n := range []int{benchSmall, benchMedium, benchLarge} {
		for _, regime := range []benchRegime{benchSparse, benchGrouped, benchDense, benchNone} {
			b.Run(fmt.Sprintf("%s/%d_total", regime, n), func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					p, f, o := benchInput(n, regime)
					if len(p)+len(f) != n || o.MaxPoints != n {
						b.Fatal("invalid shape")
					}
					runtime.KeepAlive(p)
					runtime.KeepAlive(f)
				}
			})
		}
	}
}
