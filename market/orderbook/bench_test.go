// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook_test measures admission, exact features and downstream rank reads.
// AI-Hints: fixtures and warm-up must remain outside the measured hot path.
package orderbook_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/orderbook"
)

// BenchmarkSnapshot isolates construction, single-rank access, counts, metrics and late rejection.
// Each regime uses the same admitted side lengths, with setup outside the timer.
func BenchmarkSnapshot(b *testing.B) {
	for _, n := range []int{1, 16, 256, orderbook.MaxLevels} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			bid, ask := book(n, n)
			ctx := context.Background()
			r := analyze(b, bid, ask, n)
			b.Run("Analyze", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := orderbook.Analyze(ctx, bid, ask, n); e != nil {
						b.Fatal(e)
					}
				}
			})
			b.Run("Bid", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := r.Bid(n - 1); e != nil {
						b.Fatal(e)
					}
				}
			})
			b.Run("Ask", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := r.Ask(n - 1); e != nil {
						b.Fatal(e)
					}
				}
			})
			b.Run("Counts", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					nb, na, err := r.Counts()
					if err != nil || nb != n || na != n {
						b.Fatal(nb, na, err)
					}
				}
			})
			b.Run("SequentialRanks", func(b *testing.B) {
				// Read both sides in best-to-worst order, as a rank-based consumer would.
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for rank := 0; rank < n; rank++ {
						if _, err := r.Bid(rank); err != nil {
							b.Fatal(err)
						}
						if _, err := r.Ask(rank); err != nil {
							b.Fatal(err)
						}
					}
				}
				b.ReportMetric(float64(2*n), "levels/op")
			})
			b.Run("Metrics", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := r.Metrics(); e != nil {
						b.Fatal(e)
					}
				}
			})
			ask[n-1].VolumeLots = 0
			b.Run("TailReject", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if r, e := orderbook.Analyze(ctx, bid, ask, 1); r != nil || !errors.Is(e, orderbook.ErrVolume) {
						b.Fatal(r, e)
					}
				}
			})
		})
	}
}

// BenchmarkAnalyzeL1 isolates the scalar facade, with the same best levels as canonical admission.
func BenchmarkAnalyzeL1(b *testing.B) {
	bids, asks := book(1, 1)
	ctx := context.Background()
	if _, err := orderbook.AnalyzeL1(ctx, bids[0], asks[0]); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := orderbook.AnalyzeL1(ctx, bids[0], asks[0]); err != nil {
			b.Fatal(err)
		}
	}
}
