// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep_test exercises traversal, validation and cancellation through the public API.
// AI-Hints: keep stop-code tests independent of the implementation loop.
package sweep_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/orderbook"
)

func TestWalkVectors(t *testing.T) {
	asks := []orderbook.Level{level(101, 3), level(103, 5)}
	bids := []orderbook.Level{level(99, 2), level(97, 2)}
	b := book(t, bids, asks)
	cases := []struct {
		name    string
		req     sweep.Request
		taken   uint64
		n       string
		stop    sweep.Stop
		checked int
	}{
		{"fill", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS}, 6, "612", sweep.Filled, 2},
		{"budget", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: 508}, 4, "406", sweep.BudgetLimit, 2},
		{"limit", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 101}, 3, "303", sweep.PriceLimit, 2},
		{"priority", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 100, UseBudget: true}, 0, "0", sweep.PriceLimit, 1},
		{"zero budget", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseBudget: true}, 0, "0", sweep.BudgetLimit, 1},
		{"exact tail", sweep.Request{Side: sweep.Buy, Lots: 9, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: 818}, 8, "818", sweep.EndOfBook, 2},
		{"exact fill", sweep.Request{Side: sweep.Buy, Lots: 8, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: 818}, 8, "818", sweep.Filled, 2},
		{"next budget", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: 303}, 3, "303", sweep.BudgetLimit, 2},
		{"next price", sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 101, UseBudget: true, BudgetTickLots: 303}, 3, "303", sweep.PriceLimit, 2},
		{"sell", sweep.Request{Side: sweep.Sell, Lots: 5, ParticipationBPS: sweep.FullBPS}, 4, "392", sweep.EndOfBook, 2},
		{"sell limit", sweep.Request{Side: sweep.Sell, Lots: 5, ParticipationBPS: sweep.FullBPS, UseLimit: true, LimitTick: 99}, 2, "198", sweep.PriceLimit, 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			r := compute(t, b, c.req)
			side := asks
			if c.req.Side == sweep.Sell {
				side = bids
			}
			witness(t, r, c.req, side)
			mustEqualString(t, r.Notional.String(), c.n, "notional")
			mustEqualInt(t, r.Checked, c.checked, "checked")
			if r.Taken != c.taken || r.Stop != c.stop {
				t.Fatalf("taken=%d stop=%d; want %d, %d", r.Taken, r.Stop, c.taken, c.stop)
			}
		})
	}
}

// TestIndependentOracle covers both directions and all combinations of explicit
// limit/budget modes on a small three-rank book. The reference enumerates vectors.
func TestIndependentOracle(t *testing.T) {
	asks := []orderbook.Level{level(4, 3), level(5, 4), level(7, 2)}
	bids := []orderbook.Level{level(3, 4), level(2, 3), level(1, 2)}
	b := book(t, bids, asks)
	for _, side := range []sweep.Side{sweep.Buy, sweep.Sell} {
		levels := asks
		if side == sweep.Sell {
			levels = bids
		}
		for _, bps := range []uint16{1, 100, 3333, 5000, 9999, sweep.FullBPS} {
			for lots := uint64(1); lots <= 10; lots++ {
				for limit := int64(0); limit <= 8; limit++ {
					q := sweep.Request{Side: side, Lots: lots, ParticipationBPS: bps, UseLimit: limit != 0, LimitTick: limit}
					checkOracle(t, b, q, levels)
					if side == sweep.Buy {
						q.UseBudget = true
						for _, budget := range []uint64{0, 1, 4, 5, 8, 15, 25} {
							q.BudgetTickLots = budget
							checkOracle(t, b, q, levels)
						}
					}
				}
			}
		}
	}
}

// FuzzSmallBooks extends the independent exact oracle with bounded generated
// inputs. Generated volumes are at most six lots, so enumeration stays small.
func FuzzSmallBooks(f *testing.F) {
	f.Add(uint8(1), uint8(2), uint8(3), uint8(6), uint8(0), uint8(4), uint8(10))
	f.Add(uint8(5), uint8(0), uint8(4), uint8(18), uint8(15), uint8(0), uint8(0))
	f.Add(uint8(3), uint8(4), uint8(5), uint8(12), uint8(35), uint8(7), uint8(25))
	f.Fuzz(func(t *testing.T, x, y, z, lots, policy, limit, budget uint8) {
		asks := []orderbook.Level{level(4, 1+uint64(x%6)), level(5, 1+uint64(y%6)), level(7, 1+uint64(z%6))}
		bids := []orderbook.Level{level(3, 1+uint64(z%6)), level(2, 1+uint64(y%6)), level(1, 1+uint64(x%6))}
		b := book(t, bids, asks)
		rates := [...]uint16{1, 100, 3333, 5000, 9999, sweep.FullBPS}
		q := sweep.Request{Side: sweep.Buy, Lots: 1 + uint64(lots%18), ParticipationBPS: rates[int(policy>>3)%len(rates)]}
		levels := asks
		if policy&1 != 0 {
			q.Side = sweep.Sell
			levels = bids
		}
		if policy&2 != 0 {
			q.UseLimit, q.LimitTick = true, 1+int64(limit%8)
		}
		if policy&4 != 0 && q.Side == sweep.Buy {
			q.UseBudget, q.BudgetTickLots = true, uint64(budget)
		}
		checkOracle(t, b, q, levels)
	})
}

func TestValidation(t *testing.T) {
	b := book(t, []orderbook.Level{level(99, 1)}, []orderbook.Level{level(101, 1)})
	q := sweep.Request{Side: sweep.Buy, Lots: 1, ParticipationBPS: sweep.FullBPS}
	ctx := context.Background()
	check := func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request, w error) {
		t.Helper()
		r, e := sweep.Compute(c, b, q)
		mustErrorIs(t, e, w)
		mustNilState(t, r, true, "error result")
	}
	check(nil, nil, sweep.Request{}, sweep.ErrNilContext)
	c, cancel := context.WithCancel(ctx)
	cancel()
	check(c, nil, sweep.Request{}, context.Canceled)
	deadline, cancelDeadline := context.WithDeadline(ctx, time.Unix(0, 0))
	defer cancelDeadline()
	check(deadline, nil, sweep.Request{}, context.DeadlineExceeded)
	for _, tc := range []struct {
		book  *orderbook.SnapshotResult
		cause error
	}{{nil, orderbook.ErrNilResult}, {&orderbook.SnapshotResult{}, orderbook.ErrUninitialized}} {
		// The very same error must match both layers; an invalid request cannot mask it.
		r, err := sweep.Compute(ctx, tc.book, sweep.Request{})
		mustNilState(t, r, true, "snapshot error result")
		mustErrorIs(t, err, sweep.ErrSnapshot)
		mustErrorIs(t, err, tc.cause)
	}
	check(ctx, b, sweep.Request{}, sweep.ErrSide)
	check(ctx, b, sweep.Request{Side: sweep.Buy}, sweep.ErrQuantity)
	check(ctx, b, sweep.Request{Side: sweep.Buy, Lots: 1}, sweep.ErrParticipation)
	x := q
	x.ParticipationBPS = sweep.FullBPS + 1
	check(ctx, b, x, sweep.ErrParticipation)
	x = q
	x.LimitTick = 1
	check(ctx, b, x, sweep.ErrLimit)
	x = q
	x.UseLimit = true
	check(ctx, b, x, sweep.ErrLimit)
	x.LimitTick = -1
	check(ctx, b, x, sweep.ErrLimit)
	x = q
	x.BudgetTickLots = 1
	check(ctx, b, x, sweep.ErrBudget)
	x = q
	x.Side = sweep.Sell
	x.UseBudget = true
	check(ctx, b, x, sweep.ErrBudget)
}

func TestCancellationPhases(t *testing.T) {
	asks := make([]orderbook.Level, 600)
	for i := range asks {
		asks[i] = level(int64(101+i), 1)
	}
	b := book(t, []orderbook.Level{level(99, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: 601, ParticipationBPS: sweep.FullBPS}
	base, cancel := context.WithCancel(context.Background())
	c := &pollingContext{Context: base, cancel: cancel}
	_, e := sweep.Compute(c, b, q)
	if e != nil {
		t.Fatal(e)
	}
	cancel()
	// Three rank blocks per pass plus admission/publication phase boundaries.
	// Extra polling is permitted; missing logical blocks are not.
	if c.calls < 2*((len(asks)+255)/256)+5 {
		t.Fatalf("insufficient context polls: %d", c.calls)
	}
	for i := 1; i <= c.calls; i++ {
		base, cancel := context.WithCancel(context.Background())
		p := &pollingContext{Context: base, cancel: cancel, at: i}
		r, e := sweep.Compute(p, b, q)
		cancel()
		mustErrorIs(t, e, context.Canceled)
		if r != nil {
			t.Fatalf("publication at poll %d", i)
		}
	}
}

// TestConcurrentOwnership detects shared numeric state or witness storage under race instrumentation.
func TestConcurrentOwnership(t *testing.T) {
	b := book(t, []orderbook.Level{level(99, 1)}, []orderbook.Level{level(101, 3), level(103, 5)})
	q := sweep.Request{Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS}
	var wg sync.WaitGroup
	errs := make(chan bool, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, e := sweep.Compute(context.Background(), b, q)
			if e != nil || r.Notional.String() != "612" {
				errs <- true
				return
			}
			r.Notional.SetInt64(0)
			r.VWAP.SetInt64(0)
			r.CostFromBest.SetInt64(0)
			r.Parts[0] = sweep.Part{}
		}()
	}
	wg.Wait()
	close(errs)
	if len(errs) > 0 {
		t.Fatal("shared result")
	}
	if compute(t, b, q).Notional.String() != "612" {
		t.Fatal("mutated snapshot")
	}
}

// TestZeroCapacityGateOrder ensures a skipped level does not bypass either gate.
func TestZeroCapacityGateOrder(t *testing.T) {
	asks := []orderbook.Level{level(101, 99), level(102, 199)}
	b := book(t, []orderbook.Level{level(99, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: 2, ParticipationBPS: 100, UseBudget: true, BudgetTickLots: 100}
	r := compute(t, b, q)
	witness(t, r, q, asks)
	if r.Stop != sweep.BudgetLimit || r.Checked != 1 || r.Taken != 0 {
		t.Fatalf("budget must precede zero participation: %+v", r)
	}
	q.UseLimit, q.LimitTick = true, 100
	r = compute(t, b, q)
	witness(t, r, q, asks)
	if r.Stop != sweep.PriceLimit || r.Checked != 1 || r.Taken != 0 {
		t.Fatalf("price must precede budget and zero participation: %+v", r)
	}
}

// TestMaximumParts admits the actual owner's full-side bound, not feature Depth.
// The zero-capacity counterpart visits the same extent without a parts allocation.
func TestMaximumParts(t *testing.T) {
	asks := make([]orderbook.Level, orderbook.MaxLevels)
	for i := range asks {
		asks[i] = level(101+int64(i), 1)
	}
	b := book(t, []orderbook.Level{level(99, 1)}, asks)
	q := sweep.Request{Side: sweep.Buy, Lots: uint64(len(asks)) + 1, ParticipationBPS: sweep.FullBPS}
	r := compute(t, b, q)
	witness(t, r, q, asks)
	mustEqualInt(t, len(r.Parts), orderbook.MaxLevels, "maximum part count")
	if r.Stop != sweep.EndOfBook || r.Remaining != 1 || r.Taken != uint64(len(asks)) {
		t.Fatalf("maximum depth did not retain full side: taken=%d remaining=%d stop=%d", r.Taken, r.Remaining, r.Stop)
	}
	q.ParticipationBPS = 1
	r = compute(t, b, q)
	witness(t, r, q, asks)
	if r.Stop != sweep.EndOfBook || r.Taken != 0 || r.Checked != len(asks) {
		t.Fatalf("maximum depth zero capacity: %+v", r)
	}
}

// TestFacadeEquivalence guards every convenience entry point against policy drift.
// It compares all exact fields and classifications with a separately constructed
// canonical Request, including explicit zero budget and invalid limit/participation.
func TestFacadeEquivalence(t *testing.T) {
	type facade func(context.Context, *orderbook.SnapshotResult, sweep.Request) (*sweep.Result, error)
	ctx := context.Background()
	asks := []orderbook.Level{level(101, 3), level(103, 5), level(108, 19)}
	bids := []orderbook.Level{level(99, 4), level(97, 6)}
	b := book(t, bids, asks)
	// The adapters pass exactly the fields offered by each public signature.
	cases := []struct {
		name string
		req  sweep.Request
		call facade
	}{
		{"Buy", sweep.Request{Side: sweep.Buy}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeBuy(c, b, q.Lots, q.ParticipationBPS)
		}},
		{"Sell", sweep.Request{Side: sweep.Sell}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeSell(c, b, q.Lots, q.ParticipationBPS)
		}},
		{"BuyLimit", sweep.Request{Side: sweep.Buy, UseLimit: true, LimitTick: 103}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeBuyLimit(c, b, q.Lots, q.ParticipationBPS, q.LimitTick)
		}},
		{"SellLimit", sweep.Request{Side: sweep.Sell, UseLimit: true, LimitTick: 97}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeSellLimit(c, b, q.Lots, q.ParticipationBPS, q.LimitTick)
		}},
		{"BuyBudget", sweep.Request{Side: sweep.Buy, UseBudget: true, BudgetTickLots: 508}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeBuyBudget(c, b, q.Lots, q.ParticipationBPS, q.BudgetTickLots)
		}},
		{"BuyBudgetLimit", sweep.Request{Side: sweep.Buy, UseLimit: true, LimitTick: 101, UseBudget: true, BudgetTickLots: 303}, func(c context.Context, b *orderbook.SnapshotResult, q sweep.Request) (*sweep.Result, error) {
			return sweep.ComputeBuyBudgetLimit(c, b, q.Lots, q.ParticipationBPS, q.LimitTick, q.BudgetTickLots)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q := tc.req
			q.Lots, q.ParticipationBPS = 6, sweep.FullBPS
			levels := asks
			if q.Side == sweep.Sell {
				levels = bids
			}
			// Both successful witnesses must be exact and independently owned.
			for _, rate := range []uint16{1, 5000, sweep.FullBPS} {
				q.ParticipationBPS = rate
				got, err := tc.call(ctx, b, q)
				if err != nil || got.IsNil() {
					t.Fatalf("facade: %v, %v", got, err)
				}
				want := compute(t, b, q)
				witness(t, got, q, levels)
				sameWitness(t, got, want)
				if got.Notional == want.Notional {
					t.Fatal("aliased facade result")
				}
			}
			// Compare categories, not strings or the addresses of wrapped errors.
			check := func(c context.Context, snapshot *orderbook.SnapshotResult, q sweep.Request, targets ...error) {
				t.Helper()
				got, err := tc.call(c, snapshot, q)
				canonical, original := sweep.Compute(c, snapshot, q)
				if !got.IsNil() || !canonical.IsNil() || err == nil || original == nil {
					t.Fatalf("failure publication: %v %v / %v %v", got, err, canonical, original)
				}
				for _, target := range targets {
					mustErrorIs(t, err, target)
					mustErrorIs(t, original, target)
				}
			}
			check(nil, nil, q, sweep.ErrNilContext)
			c, cancel := context.WithCancel(ctx)
			cancel()
			check(c, nil, q, context.Canceled)
			check(ctx, nil, q, sweep.ErrSnapshot, orderbook.ErrNilResult)
			check(ctx, &orderbook.SnapshotResult{}, q, sweep.ErrSnapshot, orderbook.ErrUninitialized)
			invalid := q
			invalid.Lots = 0
			invalid.ParticipationBPS = 0
			check(ctx, b, invalid, sweep.ErrQuantity)
			invalid.Lots = q.Lots
			check(ctx, b, invalid, sweep.ErrParticipation)
			invalid.ParticipationBPS = sweep.FullBPS + 1
			check(ctx, b, invalid, sweep.ErrParticipation)
			if q.UseLimit {
				invalid = q
				invalid.LimitTick = 0
				check(ctx, b, invalid, sweep.ErrLimit)
				invalid.LimitTick = -1
				check(ctx, b, invalid, sweep.ErrLimit)
			}
			if q.UseBudget {
				q.BudgetTickLots = 0
				got, err := tc.call(ctx, b, q)
				if err != nil || got.IsNil() || got.Taken != 0 || got.Stop != sweep.BudgetLimit {
					t.Fatalf("zero budget: %v %v", got, err)
				}
				sameWitness(t, got, compute(t, b, q))
			}
		})
	}
}

// TestResultNilability keeps identity, readiness and zero consumption distinct.
// This local structural interface is identical to core.Nilable's method set,
// without introducing graph/core as a dependency of sweep or its tests.
func TestResultNilability(t *testing.T) {
	type nilable interface{ IsNil() bool }
	var absent *sweep.Result
	var boxed nilable = absent
	if boxed == nil || !boxed.IsNil() {
		t.Fatal("typed nil identity lost")
	}
	var zero sweep.Result
	if zero.IsNil() {
		t.Fatal("zero object is not a nil pointer")
	}
	p, err := absent.Part(0)
	if p != (sweep.Part{}) || !errors.Is(err, sweep.ErrNilResult) {
		t.Fatalf("nil Part: %+v %v", p, err)
	}
	p, err = zero.Part(0)
	if p != (sweep.Part{}) || !errors.Is(err, sweep.ErrIndex) {
		t.Fatalf("zero Part: %+v %v", p, err)
	}
	b := book(t, []orderbook.Level{level(1, 1)}, []orderbook.Level{level(2, 1)})
	r, err := sweep.ComputeBuyBudget(context.Background(), b, 1, sweep.FullBPS, 0)
	if err != nil || r.IsNil() || r.Stop != sweep.BudgetLimit || r.Notional == nil || r.Notional.Sign() != 0 || r.VWAP != nil || r.CostFromBest != nil || r.Parts != nil {
		t.Fatalf("zero-taken success: %+v %v", r, err)
	}
	p, err = r.Part(0)
	if p != (sweep.Part{}) || !errors.Is(err, sweep.ErrIndex) {
		t.Fatalf("no-part witness: %+v %v", p, err)
	}
}
