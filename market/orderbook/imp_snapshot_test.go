// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook_test checks the external snapshot lifecycle and refusal protocol.
// AI-Hints: no private constructor or partial result can bypass public admission.
package orderbook_test

import (
	"context"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/market/orderbook"
)

// TestTwoDepths anchors both requested depths to the exact published vectors.
func TestTwoDepths(t *testing.T) {
	b := []orderbook.Level{{PriceTick: 100, VolumeLots: 8}, {PriceTick: 99, VolumeLots: 2}}
	a := []orderbook.Level{{PriceTick: 102, VolumeLots: 2}, {PriceTick: 104, VolumeLots: 18}}
	for k := 1; k <= 2; k++ {
		r := analyze(t, b, a, k)
		m := metrics(t, r)
		rat(t, m.Mid, "101")
		rat(t, m.WeightedMid, "508/5")
		if k == 1 {
			rat(t, m.Imbalance, "3/5")
			if m.BidLots != 8 || m.AskLots != 2 {
				t.Fatal(m)
			}
		} else {
			rat(t, m.Imbalance, "-1/3")
			if m.BidLots != 10 || m.AskLots != 20 {
				t.Fatal(m)
			}
		}
		if m.Depth != k || m.BidCount != 2 || m.AskCount != 2 || m.SpreadTicks != 2 || m.BestBid != b[0] || m.BestAsk != a[0] {
			t.Fatal(m)
		}
		x, e := r.Bid(1)
		if e != nil || x != b[1] {
			t.Fatal(x, e)
		}
		x, e = r.Ask(1)
		if e != nil || x != a[1] {
			t.Fatal(x, e)
		}
	}
}

// TestPrecedence covers shape, resource admission, per-row errors and numerical refusal.
func TestPrecedence(t *testing.T) {
	b, a := book(13, 14)
	empty := []orderbook.Level{}
	badB, badA := book(13, 14)
	badB[12].PriceTick = 0
	badA[13].VolumeLots = 0
	dupB, dupA := book(13, 14)
	dupB[12] = dupB[11]
	dupA[13] = dupA[12]
	locked := []orderbook.Level{{PriceTick: b[0].PriceTick, VolumeLots: 1}}
	crossed := []orderbook.Level{{PriceTick: b[0].PriceTick - 1, VolumeLots: 1}}
	overB, overA := book(13, 14)
	overB[0].VolumeLots = math.MaxUint64
	overA[0].VolumeLots = math.MaxUint64
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, c := range []struct {
		name string
		ctx  context.Context
		b, a []orderbook.Level
		k    int
		want error
	}{
		{"nil ctx", nil, nil, nil, 0, orderbook.ErrNilContext},
		{"canceled", ctx, nil, nil, 0, context.Canceled},
		{"nil bid", context.Background(), nil, empty, 0, orderbook.ErrNilSide},
		{"nil ask", context.Background(), empty, nil, 0, orderbook.ErrNilSide},
		{"empty bid", context.Background(), empty, a, 0, orderbook.ErrEmptySide},
		{"empty ask", context.Background(), b, empty, 0, orderbook.ErrEmptySide},
		{"bid limit", context.Background(), make([]orderbook.Level, orderbook.MaxLevels+1), a, 0, orderbook.ErrLimit},
		{"ask limit", context.Background(), b, make([]orderbook.Level, orderbook.MaxLevels+1), 0, orderbook.ErrLimit},
		{"depth zero", context.Background(), b, a, 0, orderbook.ErrDepth},
		{"depth bid", context.Background(), b, a, 14, orderbook.ErrDepth},
		{"depth ask", context.Background(), a, b, 14, orderbook.ErrDepth},
		{"tail price", context.Background(), badB, badA, 1, orderbook.ErrPrice},
		{"tail volume", context.Background(), b, badA, 1, orderbook.ErrVolume},
		{"bid duplicate", context.Background(), dupB, a, 1, orderbook.ErrOrder},
		{"ask duplicate", context.Background(), b, dupA, 1, orderbook.ErrOrder},
		{"locked", context.Background(), b, locked, 1, orderbook.ErrCrossed},
		{"crossed", context.Background(), b, crossed, 1, orderbook.ErrCrossed},
		{"volume before overflow", context.Background(), overB, badA, 2, orderbook.ErrVolume},
		{"bid overflow", context.Background(), overB, a, 2, orderbook.ErrOverflow},
		{"ask overflow", context.Background(), b, overA, 2, orderbook.ErrOverflow},
	} {
		t.Run(c.name, func(t *testing.T) {
			r, e := orderbook.Analyze(c.ctx, c.b, c.a, c.k)
			mustErrorIs(t, e, c.want)
			if r != nil {
				t.Fatal("partial result")
			}
		})
	}
}

// TestDetached checks caller memory isolation, reader concurrency and zero-valued failures.
func TestDetached(t *testing.T) {
	b, a := book(300, 513)
	r := analyze(t, b, a, 12)
	want := metrics(t, r)
	for i := range b {
		b[i] = orderbook.Level{}
	}
	for i := range a {
		a[i] = orderbook.Level{}
	}
	m := metrics(t, r)
	m.Mid.Num().SetInt64(-9)
	m.WeightedMid.Denom().SetInt64(7)
	m.Imbalance.Num().SetInt64(999)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				v, e := r.Metrics()
				if e != nil || v.Mid.Cmp(want.Mid) != 0 || v.WeightedMid.Cmp(want.WeightedMid) != 0 || v.Imbalance.Cmp(want.Imbalance) != 0 {
					t.Error("alias", e)
					return
				}
				// Each reader owns all three rationals, even when values happen to coincide.
				v.Mid.Num().SetInt64(0)
				v.WeightedMid.Denom().SetInt64(17)
				v.Imbalance.SetInt64(-1)
				nb, na, e := r.Counts()
				if e != nil || nb != 300 || na != 513 {
					t.Error(nb, na, e)
				}
				x, e := r.Bid(299)
				if e != nil || x.PriceTick != 199402 {
					t.Error(x, e)
				}
				y, e := r.Ask(512)
				if e != nil || y.PriceTick != 201538 {
					t.Error(y, e)
				}
			}
		}()
	}
	wg.Wait()
	for _, c := range []struct {
		r    *orderbook.SnapshotResult
		want error
	}{{nil, orderbook.ErrNilResult}, {&orderbook.SnapshotResult{}, orderbook.ErrUninitialized}} {
		m, e := c.r.Metrics()
		mustErrorIs(t, e, c.want)
		if m != (orderbook.Metrics{}) {
			t.Fatal(m)
		}
		x, e := c.r.Bid(-1)
		mustErrorIs(t, e, c.want)
		if x != (orderbook.Level{}) {
			t.Fatal(x)
		}
		x, e = c.r.Ask(-1)
		mustErrorIs(t, e, c.want)
		if x != (orderbook.Level{}) {
			t.Fatal(x)
		}
	}
	for _, i := range []int{-1, 300} {
		x, e := r.Bid(i)
		mustErrorIs(t, e, orderbook.ErrIndex)
		if x != (orderbook.Level{}) {
			t.Fatal(x)
		}
	}
	for _, i := range []int{-1, 513} {
		x, e := r.Ask(i)
		mustErrorIs(t, e, orderbook.ErrIndex)
		if x != (orderbook.Level{}) {
			t.Fatal(x)
		}
	}
}

// TestCancellationEveryPoll checks all independently enumerated cancellation boundaries.
func TestCancellationEveryPoll(t *testing.T) {
	b, a := book(513, 769)
	baseline := newCounting(t, 1000)
	r, e := orderbook.Analyze(baseline, b, a, 513)
	if e != nil || r == nil {
		t.Fatal(e)
	}
	// Independent phase schedule: initial admission (1), bid/ask validation (3+4),
	// two prefixes (3+3), copies (1+3 and 1+4), final publication (1).
	const wantPolls = 24
	if baseline.calls != wantPolls {
		t.Fatalf("poll schedule: got %d want %d", baseline.calls, wantPolls)
	}
	for i := 1; i <= baseline.calls; i++ {
		c := newCounting(t, i)
		r, e := orderbook.Analyze(c, b, a, 513)
		mustErrorIs(t, e, context.Canceled)
		if r != nil || c.calls != i {
			t.Fatal(i, c.calls, r)
		}
	}
}

// TestMaximumBook verifies both full-size copies and every retained rank.
func TestMaximumBook(t *testing.T) {
	b, a := book(orderbook.MaxLevels, orderbook.MaxLevels)
	r := analyze(t, b, a, len(b))
	m := metrics(t, r)
	if m.BidCount != len(b) || m.AskCount != len(a) {
		t.Fatal(m)
	}
	for i := range b {
		x, e := r.Bid(i)
		if e != nil || x != b[i] {
			t.Fatal(i, x, e)
		}
		x, e = r.Ask(i)
		if e != nil || x != a[i] {
			t.Fatal(i, x, e)
		}
	}
}

// TestAccessProjections verifies structural nilability and the allocation-free rank bounds.
// A typed nil interface and an ordinary zero result have different access contracts.
func TestAccessProjections(t *testing.T) {
	type nilable interface{ IsNil() bool }
	var absent *orderbook.SnapshotResult
	var boxed nilable = absent
	if boxed == nil || !boxed.IsNil() {
		t.Fatal("typed nil not recognized")
	}
	for _, tc := range []struct {
		r    *orderbook.SnapshotResult
		want error
	}{
		{absent, orderbook.ErrNilResult}, {&orderbook.SnapshotResult{}, orderbook.ErrUninitialized},
	} {
		if tc.r.IsNil() != (tc.r == nil) {
			t.Fatal("nilability is not readiness")
		}
		nb, na, err := tc.r.Counts()
		mustErrorIs(t, err, tc.want)
		if nb != 0 || na != 0 {
			t.Fatal("partial counts", nb, na)
		}
	}
	b, a := book(17, 29)
	r := analyze(t, b, a, 1)
	boxed = r
	if boxed.IsNil() {
		t.Fatal("successful result is nil")
	}
	nb, na, err := r.Counts()
	if err != nil || nb != 17 || na != 29 {
		t.Fatal(nb, na, err)
	}
	m := metrics(t, r)
	if nb != m.BidCount || na != m.AskCount {
		t.Fatal("inconsistent extents")
	}
	// Confirm the fast-path contract with a warmed, allocation-measured read loop.
	if got := testing.AllocsPerRun(100, func() {
		n, k, e := r.Counts()
		x, e1 := r.Bid(n - 1)
		y, e2 := r.Ask(k - 1)
		if e != nil || e1 != nil || e2 != nil || x != b[16] || y != a[28] {
			t.Error("bad rank projection")
		}
	}); got != 0 {
		t.Fatalf("rank/count allocations: %g", got)
	}
}

// TestAnalyzeL1Equivalence compares the scalar facade to the original canonical API.
// It tests both successful exact values and the reachable L1 rejection classes.
func TestAnalyzeL1Equivalence(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, release := context.WithDeadline(ctx, time.Time{})
	defer release()
	goodB := orderbook.Level{PriceTick: 100, VolumeLots: math.MaxUint64}
	goodA := orderbook.Level{PriceTick: 102, VolumeLots: math.MaxUint64 - 1}
	for _, tc := range []struct {
		name string
		ctx  context.Context
		b, a orderbook.Level
		want error
	}{
		{"wide valid", ctx, goodB, goodA, nil},
		{"nil context", nil, goodB, goodA, orderbook.ErrNilContext},
		{"canceled", canceled, orderbook.Level{}, orderbook.Level{}, context.Canceled},
		{"deadline", expired, goodB, goodA, context.DeadlineExceeded},
		{"bid price", ctx, orderbook.Level{}, goodA, orderbook.ErrPrice},
		{"ask volume", ctx, goodB, orderbook.Level{PriceTick: 102}, orderbook.ErrVolume},
		{"locked", ctx, goodB, orderbook.Level{PriceTick: 100, VolumeLots: 1}, orderbook.ErrCrossed},
		{"crossed", ctx, goodB, orderbook.Level{PriceTick: 99, VolumeLots: 1}, orderbook.ErrCrossed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := orderbook.AnalyzeL1(tc.ctx, tc.b, tc.a)
			want, canonicalErr := orderbook.Analyze(tc.ctx, []orderbook.Level{tc.b}, []orderbook.Level{tc.a}, 1)
			mustErrorIs(t, err, tc.want)
			mustErrorIs(t, canonicalErr, tc.want)
			if tc.want != nil {
				if got != nil || want != nil {
					t.Fatal("partial L1")
				}
				return
			}
			mustEqualMetrics(t, metrics(t, got), metrics(t, want))
			_, rankErr := got.Ask(1)
			mustErrorIs(t, rankErr, orderbook.ErrIndex)
		})
	}
}

// TestValidationPhaseConflicts anchors first-detected errors across and within rows.
// It includes errors after a full 256-level block and before any prefix accumulation.
func TestValidationPhaseConflicts(t *testing.T) {
	ctx := context.Background()
	t.Run("row priority", func(t *testing.T) {
		b, a := book(258, 258)
		b[257] = orderbook.Level{}
		mustReject(t, ctx, b, a, 1, orderbook.ErrPrice)
		b[257].PriceTick = b[256].PriceTick
		mustReject(t, ctx, b, a, 1, orderbook.ErrVolume)
		b[257].VolumeLots = 1
		mustReject(t, ctx, b, a, 1, orderbook.ErrOrder)
		b[257].PriceTick = b[256].PriceTick + 1
		mustReject(t, ctx, b, a, 1, orderbook.ErrOrder)
	})
	t.Run("bid row before ask price", func(t *testing.T) {
		b, a := book(258, 258)
		b[257].VolumeLots = 0
		a[0].PriceTick = -1
		mustReject(t, ctx, b, a, 1, orderbook.ErrVolume)
	})
	t.Run("crossing before carries", func(t *testing.T) {
		b, a := book(258, 258)
		b[0].VolumeLots = math.MaxUint64
		a[0].PriceTick = b[0].PriceTick
		mustReject(t, ctx, b, a, 2, orderbook.ErrCrossed)
		a[257].VolumeLots = 0
		mustReject(t, ctx, b, a, 2, orderbook.ErrVolume)
	})
	t.Run("cancel before bad second block", func(t *testing.T) {
		b, a := book(257, 257)
		b[256].VolumeLots = 0
		// Initial admission, first bid block, then poll before rank 256.
		c := newCounting(t, 3)
		mustReject(t, c, b, a, 1, context.Canceled)
		mustReject(t, ctx, b, a, 1, orderbook.ErrVolume)
	})
	t.Run("rank extremes", func(t *testing.T) {
		b, a := book(2, 3)
		r := analyze(t, b, a, 1)
		for _, rank := range []int{math.MinInt, math.MaxInt} {
			x, e := r.Bid(rank)
			mustErrorIs(t, e, orderbook.ErrIndex)
			if x != (orderbook.Level{}) {
				t.Fatal(x)
			}
			x, e = r.Ask(rank)
			mustErrorIs(t, e, orderbook.ErrIndex)
			if x != (orderbook.Level{}) {
				t.Fatal(x)
			}
		}
	})
}

// TestDetachedSubslice proves the retained data do not alias caller buffers or returned levels.
// It exercises nonzero source offsets and different side lengths across copy boundaries.
func TestDetachedSubslice(t *testing.T) {
	b, a := book(600, 700)
	bids, asks := b[17:530], a[21:536]
	r := analyze(t, bids, asks, 1)
	expectedB := append([]orderbook.Level(nil), bids...)
	expectedA := append([]orderbook.Level(nil), asks...)
	expectedM := metrics(t, r)
	clear(b)
	clear(a)
	for i, want := range expectedB {
		got, e := r.Bid(i)
		if e != nil || got != want {
			t.Fatal(i, got, e)
		}
	}
	for i, want := range expectedA {
		got, e := r.Ask(i)
		if e != nil || got != want {
			t.Fatal(i, got, e)
		}
	}
	x, e := r.Bid(0)
	if e != nil {
		t.Fatal(e)
	}
	x.VolumeLots = 0
	got, e := r.Bid(0)
	if e != nil || got != expectedB[0] || x == got {
		t.Fatal(got, e)
	}
	m := metrics(t, r)
	// Mutate every numerator and denominator; independent values must remain canonical.
	m.Mid.Num().SetInt64(0)
	m.Mid.Denom().SetInt64(13)
	m.WeightedMid.Num().SetInt64(0)
	m.WeightedMid.Denom().SetInt64(17)
	m.Imbalance.Num().SetInt64(0)
	m.Imbalance.Denom().SetInt64(19)
	mustEqualMetrics(t, metrics(t, r), expectedM)
}
