// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep_test anchors exact numeric and ownership contracts.
// AI-Hints: compare exact rationals; never use floating tolerances for integer grids.
package sweep_test

import (
	"context"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/orderbook"
)

// TestWideAmounts anchors the exact signed-price/unsigned-volume product bound.
func TestWideAmounts(t *testing.T) {
	asks := []orderbook.Level{level(math.MaxInt64, math.MaxUint64)}
	b := book(t, []orderbook.Level{level(1, 1)}, asks)
	for _, bps := range []uint16{1, 100, 9999, sweep.FullBPS} {
		q := sweep.Request{Side: sweep.Buy, Lots: math.MaxUint64, ParticipationBPS: bps}
		r := compute(t, b, q)
		witness(t, r, q, asks)
		if bps == 1 && r.Taken != 1844674407370955 {
			t.Fatal(r.Taken)
		}
		if bps == sweep.FullBPS && (r.Notional.BitLen() != 127 || r.Notional.String() != "170141183460469231704017187605319778305") {
			t.Fatal(r.Notional)
		}
	}
	// Two products exercise the low-word carry without overflowing total lots.
	asks = []orderbook.Level{level(math.MaxInt64-1, 3), level(math.MaxInt64, math.MaxUint64)}
	b = book(t, []orderbook.Level{level(1, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: math.MaxUint64, ParticipationBPS: sweep.FullBPS}
	witness(t, compute(t, b, q), q, asks)
}

// TestRoundingAndAccess separates original rank, compact position and nil access.
func TestRoundingAndAccess(t *testing.T) {
	asks := []orderbook.Level{level(101, 99), level(102, 199)}
	b := book(t, []orderbook.Level{level(99, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: 2, ParticipationBPS: 100}
	r := compute(t, b, q)
	witness(t, r, q, asks)
	if r.Taken != 1 || r.CostFromBest.Cmp(big.NewRat(1, 1)) != 0 || r.Parts[0].Rank != 1 {
		t.Fatal(r)
	}
	p, e := r.Part(0)
	if e != nil || p != r.Parts[0] {
		t.Fatal(p, e)
	}
	p.TakenLots = 0
	if r.Parts[0].TakenLots != 1 {
		t.Fatal("alias")
	}
	for _, i := range []int{-1, 1} {
		p, e = r.Part(i)
		mustErrorIs(t, e, sweep.ErrIndex)
		if p != (sweep.Part{}) {
			t.Fatal(p)
		}
	}
	var nilResult *sweep.Result
	p, e = nilResult.Part(-1)
	mustErrorIs(t, e, sweep.ErrNilResult)
	if p != (sweep.Part{}) {
		t.Fatal(p)
	}
	p, e = (&sweep.Result{}).Part(0)
	mustErrorIs(t, e, sweep.ErrIndex)
	if p != (sweep.Part{}) {
		t.Fatal(p)
	}
	q.ParticipationBPS = 1
	r = compute(t, b, q)
	witness(t, r, q, asks)
	if r.Stop != sweep.EndOfBook || r.Checked != 2 {
		t.Fatal(r)
	}
}

// TestMetamorphic checks limit relaxation, irrelevant tail and requested-size effects.
func TestMetamorphic(t *testing.T) {
	bids := []orderbook.Level{level(99, 1)}
	asks := []orderbook.Level{level(101, 3), level(103, 5)}
	b := book(t, bids, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 101}
	a := compute(t, b, q)
	q.LimitTick = 103
	r := compute(t, b, q)
	if r.Taken < a.Taken {
		t.Fatal("limit monotonicity")
	}
	tail := book(t, bids, []orderbook.Level{asks[0], asks[1], level(105, 100)})
	s := compute(t, tail, q)
	sameWitness(t, r, s)
	q.UseBudget = true
	q.BudgetTickLots = 508
	q.Lots = 1
	a = compute(t, b, q)
	q.Lots = 6
	r = compute(t, b, q)
	if r.VWAP.Cmp(a.VWAP) < 0 {
		t.Fatal("request monotonicity")
	}
}

// TestMaximumBudget checks unsigned affordability at the signed tick boundary.
func TestMaximumBudget(t *testing.T) {
	asks := []orderbook.Level{level(math.MaxInt64, math.MaxUint64)}
	b := book(t, []orderbook.Level{level(1, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: math.MaxUint64, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: math.MaxUint64}
	r := compute(t, b, q)
	witness(t, r, q, asks)
	if r.Stop != sweep.BudgetLimit || r.Taken != 2 || r.Notional.Uint64() != math.MaxUint64-1 {
		t.Fatalf("maximum budget: %+v", r)
	}
	// A valid two-sided book also supports a very wide sale nominal.
	bids := []orderbook.Level{level(math.MaxInt64-1, math.MaxUint64)}
	b = book(t, bids, []orderbook.Level{level(math.MaxInt64, 1)})
	q.Side, q.UseBudget, q.BudgetTickLots = sweep.Sell, false, 0
	r = compute(t, b, q)
	witness(t, r, q, bids)
	if r.Stop != sweep.Filled || r.Taken != math.MaxUint64 || r.Notional.BitLen() != 127 {
		t.Fatalf("maximum sale: %+v", r)
	}
}

// TestSellSkippedBest checks the original-best baseline in the opposite direction.
func TestSellSkippedBest(t *testing.T) {
	bids := []orderbook.Level{level(99, 99), level(97, 199)}
	b := book(t, bids, []orderbook.Level{level(101, 1)})
	q := sweep.Request{Side: sweep.Sell, Lots: 2, ParticipationBPS: 100}
	r := compute(t, b, q)
	witness(t, r, q, bids)
	if r.Stop != sweep.EndOfBook || r.Taken != 1 || r.Parts[0].Rank != 1 || r.CostFromBest.Cmp(big.NewRat(2, 1)) != 0 {
		t.Fatalf("sell best baseline: %+v", r)
	}
}

// TestDetachedFields demonstrates independence of all mutable numeric objects,
// repeated results, and the snapshot itself after an invocation returns.
func TestDetachedFields(t *testing.T) {
	bids := []orderbook.Level{level(99, 10), level(97, 20)}
	asks := []orderbook.Level{level(101, 3), level(103, 5)}
	b := book(t, bids, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS}
	a, expected := compute(t, b, q), compute(t, b, q)
	// The metrics of a different feature depth must not affect the witness.
	b2, err := orderbook.Analyze(context.Background(), bids, asks, 2)
	if err != nil {
		t.Fatal(err)
	}
	sameWitness(t, expected, compute(t, b2, q))
	// Mutating each output must leave the other exact numbers in the same result intact.
	a.Notional.SetInt64(-7)
	mustEqualString(t, a.VWAP.RatString(), "102", "VWAP independent of Notional")
	mustEqualString(t, a.CostFromBest.RatString(), "1", "cost independent of Notional")
	a.VWAP.SetInt64(-8)
	mustEqualString(t, a.CostFromBest.RatString(), "1", "cost independent of VWAP")
	a.CostFromBest.SetInt64(-9)
	mustEqualString(t, a.VWAP.RatString(), "-8", "VWAP independent of cost")
	a.Parts[0] = sweep.Part{}
	sameWitness(t, expected, compute(t, b, q))
	// Returned Metrics are detached too; mutating them cannot corrupt a later sweep.
	m, err := b.Metrics()
	if err != nil {
		t.Fatal(err)
	}
	m.Mid.SetInt64(0)
	m.WeightedMid.SetInt64(0)
	m.Imbalance.SetInt64(0)
	sameWitness(t, expected, compute(t, b, q))
	// No reader is concurrent here. Even replacing the local snapshot object cannot
	// invalidate an already published witness, which owns only scalar rank records.
	*b = orderbook.SnapshotResult{}
	witness(t, expected, q, asks)
	// A struct copy is explicitly shallow, not an alternative deep-copy API.
	shallow := *expected
	if shallow.Notional != expected.Notional || shallow.VWAP != expected.VWAP || shallow.CostFromBest != expected.CostFromBest || &shallow.Parts[0] != &expected.Parts[0] {
		t.Fatal("unexpected shallow-copy contract")
	}
}

// TestEveryParticipationAtUint64Limit exhausts the finite participation domain
// on the largest unsigned volume. The exact oracle does not use quotient splitting.
// This catches direct-product overflow, off-by-one rates and rounding drift.
func TestEveryParticipationAtUint64Limit(t *testing.T) {
	asks := []orderbook.Level{level(math.MaxInt64, math.MaxUint64)}
	b := book(t, []orderbook.Level{level(1, 1)}, asks)
	var previous uint64
	for rate := uint16(1); rate <= sweep.FullBPS; rate++ {
		q := sweep.Request{Side: sweep.Buy, Lots: math.MaxUint64, ParticipationBPS: rate}
		r := compute(t, b, q)
		witness(t, r, q, asks)
		want := new(big.Int).SetUint64(math.MaxUint64)
		want.Mul(want, new(big.Int).SetUint64(uint64(rate)))
		want.Quo(want, big.NewInt(10000))
		if r.Taken != want.Uint64() || r.Taken < previous || len(r.Parts) != 1 || r.Parts[0].AvailableLots != want.Uint64() || r.Checked != 1 {
			t.Fatalf("rate=%d result=%+v want=%s", rate, r, want)
		}
		previous = r.Taken
	}
}

// FuzzWideParticipation checks full-width prices/volumes and exact availability
// on a one-level book. The positive price and quantity mapping cannot wrap.
func FuzzWideParticipation(f *testing.F) {
	f.Add(uint64(math.MaxUint64), uint64(math.MaxUint64), uint64(math.MaxInt64), uint16(9999), uint64(0), false)
	f.Add(uint64(199), uint64(8), uint64(7700), uint16(100), uint64(10000000), true)
	f.Add(uint64(1), uint64(1), uint64(2), uint16(1), uint64(math.MaxUint64), true)
	f.Fuzz(func(t *testing.T, volume, lots, rawPrice uint64, rate uint16, budget uint64, useBudget bool) {
		// Admit positive levels without reducing a legitimate MaxUint64 volume.
		if volume == 0 {
			volume = 1
		}
		if lots == 0 {
			lots = 1
		}
		// Preserve every already valid coordinate, including MaxInt64.
		if rawPrice < 2 || rawPrice > uint64(math.MaxInt64) {
			rawPrice = 2 + rawPrice%uint64(math.MaxInt64-1)
		}
		price := int64(rawPrice)
		// Normalize only out-of-domain fuzz values; never underflow a zero rate.
		if rate == 0 || rate > sweep.FullBPS {
			rate = 1 + rate%sweep.FullBPS
		}
		if !useBudget {
			budget = 0
		}
		asks := []orderbook.Level{level(price, volume)}
		b := book(t, []orderbook.Level{level(1, 1)}, asks)
		q := sweep.Request{Side: sweep.Buy, Lots: lots, ParticipationBPS: rate, UseBudget: useBudget, BudgetTickLots: budget}
		r := compute(t, b, q)
		witness(t, r, q, asks)
		// Independently form the exact capacity and quantity bound using big.Int.
		a := new(big.Int).SetUint64(volume)
		a.Mul(a, new(big.Int).SetUint64(uint64(rate)))
		a.Quo(a, big.NewInt(10000))
		want := min(a.Uint64(), lots)
		if useBudget {
			want = min(want, budget/uint64(price))
		}
		stop := sweep.EndOfBook
		if useBudget && budget < uint64(price) {
			stop = sweep.BudgetLimit
		} else if want == lots {
			stop = sweep.Filled
		} else if useBudget && want < a.Uint64() {
			stop = sweep.BudgetLimit
		}
		if r.Taken != want || r.Checked != 1 || r.Stop != stop {
			t.Fatalf("wide mismatch: q=%+v result=%+v want=%d stop=%d", q, r, want, stop)
		}
	})
}
