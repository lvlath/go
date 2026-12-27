// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package orderbook_test

import (
	"context"
	"errors"
	"fmt"
	"github.com/lvlath/go/market/orderbook"
	"testing"
)

func BenchmarkSnapshot(b *testing.B) {
	for _, n := range []int{1, 16, 256, 65536} {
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
