// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep_test measures public evaluation regimes on validated books.
// AI-Hints: measure actual checked ranks, not feature depth or supplied length
// alone. Keep snapshot construction and independent witness checks off the timer.
package sweep_test

import (
	"context"
	"errors"
	"math/big"
	"runtime"
	"testing"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/orderbook"
)

// benchmarkBook generates the complete maximal matching side, with K=1.
// Unit volumes make the full-part and zero-rounded-capacity regimes comparable.
func benchmarkBook(b testing.TB) (*orderbook.SnapshotResult, []orderbook.Level) {
	b.Helper()
	asks := make([]orderbook.Level, orderbook.MaxLevels)
	for i := range asks {
		asks[i] = level(101+int64(i), 1)
	}
	return book(b, []orderbook.Level{level(99, 1)}, asks), asks
}

// BenchmarkCompute measures complete canonical calls, including Metrics,
// validation, both walks, exact-size allocation and exact-number publication.
func BenchmarkCompute(b *testing.B) {
	snapshot, asks := benchmarkBook(b)
	ctx := context.Background()
	cases := []struct {
		name    string
		request sweep.Request
		stop    sweep.Stop
		checked int
		parts   int
	}{
		{"OnePart", sweep.Request{Side: sweep.Buy, Lots: 1, ParticipationBPS: sweep.FullBPS}, sweep.Filled, 1, 1},
		{"FullSide", sweep.Request{Side: sweep.Buy, Lots: uint64(len(asks)) + 1, ParticipationBPS: sweep.FullBPS}, sweep.EndOfBook, len(asks), len(asks)},
		{"ZeroRoundedCapacity", sweep.Request{Side: sweep.Buy, Lots: 1, ParticipationBPS: 1}, sweep.EndOfBook, len(asks), 0},
		{"PriceRejected", sweep.Request{Side: sweep.Buy, Lots: 1, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 100}, sweep.PriceLimit, 1, 0},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			// Validate the exact regime and full witness before starting measurement.
			w := compute(b, snapshot, tc.request)
			witness(b, w, tc.request, asks)
			if w.Stop != tc.stop || w.Checked != tc.checked || len(w.Parts) != tc.parts {
				b.Fatalf("unexpected benchmark regime: stop=%d checked=%d parts=%d", w.Stop, w.Checked, len(w.Parts))
			}
			var result *sweep.Result
			var err error
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				result, err = sweep.Compute(ctx, snapshot, tc.request)
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			runtime.KeepAlive(result)
			// ReportMetric requires float64; only this bounded integer diagnostic is
			// converted. No price, quantity arithmetic or nominal uses binary64.
			b.ReportMetric(float64(w.Checked), "Checked/op")
		})
	}
	b.Run("InvalidParticipation", func(b *testing.B) {
		q := sweep.Request{Side: sweep.Buy, Lots: 1}
		result, err := sweep.Compute(ctx, snapshot, q)
		if result != nil || !errors.Is(err, sweep.ErrParticipation) {
			b.Fatalf("invalid-request benchmark admission: result=%v err=%v", result, err)
		}
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			result, err = sweep.Compute(ctx, snapshot, q)
			if result != nil || !errors.Is(err, sweep.ErrParticipation) {
				b.Fatalf("unexpected invalid-request result: %v, %v", result, err)
			}
		}
		b.StopTimer()
		b.ReportMetric(0, "Checked/op")
	})
}

// BenchmarkSnapshotMetrics isolates the actual mandatory dependency accessor.
// No sweep, rank traversal or fixture construction is included in the timer.
func BenchmarkSnapshotMetrics(b *testing.B) {
	snapshot, asks := benchmarkBook(b)
	m, err := snapshot.Metrics()
	if err != nil || m.AskCount != len(asks) || m.Depth != 1 || m.BestAsk != asks[0] || m.Mid == nil || m.WeightedMid == nil || m.Imbalance == nil {
		b.Fatalf("invalid Metrics benchmark fixture: %+v, %v", m, err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m, err = snapshot.Metrics()
		if err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	runtime.KeepAlive(m)
	b.ReportMetric(0, "Checked/op")
}

// BenchmarkResultAssemblyReference isolates a caller-side owning construction
// from precomputed witness facts. It is a reference measurement of exact-number
// materialization and part copying, NOT a timing of the private publisher.
// The latter cannot be invoked from the required external test package without
// expanding the production API; complete Compute benchmarks measure it in situ.
func BenchmarkResultAssemblyReference(b *testing.B) {
	snapshot, asks := benchmarkBook(b)
	for _, tc := range []struct {
		name string
		lots uint64
	}{{"OnePart", 1}, {"FullSide", uint64(len(asks)) + 1}} {
		b.Run(tc.name, func(b *testing.B) {
			q := sweep.Request{Side: sweep.Buy, Lots: tc.lots, ParticipationBPS: sweep.FullBPS}
			w := compute(b, snapshot, q)
			witness(b, w, q, asks)
			denominator := new(big.Int).SetUint64(w.Taken)
			baseline := new(big.Rat).SetInt64(asks[0].PriceTick)
			var result *sweep.Result
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				// Exact facts are precomputed; this reference does no book inspection.
				parts := make([]sweep.Part, len(w.Parts))
				copy(parts, w.Parts)
				nominal := new(big.Int).Set(w.Notional)
				vwap := new(big.Rat).SetFrac(nominal, denominator)
				cost := new(big.Rat).Sub(vwap, baseline)
				result = &sweep.Result{
					Requested: w.Requested, Taken: w.Taken, Remaining: w.Remaining,
					Notional: nominal, VWAP: vwap, CostFromBest: cost,
					Stop: w.Stop, Checked: w.Checked, Parts: parts,
				}
			}
			b.StopTimer()
			witness(b, result, q, asks)
			runtime.KeepAlive(result)
			b.ReportMetric(0, "Checked/op")
			b.ReportMetric(float64(len(w.Parts)), "Parts/op")
		})
	}
}
