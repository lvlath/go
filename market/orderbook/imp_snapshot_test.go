// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package orderbook_test

import (
	"context"
	"github.com/lvlath/go/market/orderbook"
	"math"
	"sync"
	"testing"
)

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
		{"nil ctx", nil, nil, nil, 0, orderbook.ErrNilContext}, {"canceled", ctx, nil, nil, 0, context.Canceled}, {"nil bid", context.Background(), nil, empty, 0, orderbook.ErrNilSide}, {"nil ask", context.Background(), empty, nil, 0, orderbook.ErrNilSide}, {"empty bid", context.Background(), empty, a, 0, orderbook.ErrEmptySide}, {"empty ask", context.Background(), b, empty, 0, orderbook.ErrEmptySide}, {"bid limit", context.Background(), make([]orderbook.Level, orderbook.MaxLevels+1), a, 0, orderbook.ErrLimit}, {"ask limit", context.Background(), b, make([]orderbook.Level, orderbook.MaxLevels+1), 0, orderbook.ErrLimit}, {"depth zero", context.Background(), b, a, 0, orderbook.ErrDepth}, {"depth bid", context.Background(), b, a, 14, orderbook.ErrDepth}, {"depth ask", context.Background(), a, b, 14, orderbook.ErrDepth}, {"tail price", context.Background(), badB, badA, 1, orderbook.ErrPrice}, {"tail volume", context.Background(), b, badA, 1, orderbook.ErrVolume}, {"bid duplicate", context.Background(), dupB, a, 1, orderbook.ErrOrder}, {"ask duplicate", context.Background(), b, dupA, 1, orderbook.ErrOrder}, {"locked", context.Background(), b, locked, 1, orderbook.ErrCrossed}, {"crossed", context.Background(), b, crossed, 1, orderbook.ErrCrossed}, {"volume before overflow", context.Background(), overB, badA, 2, orderbook.ErrVolume}, {"bid overflow", context.Background(), overB, a, 2, orderbook.ErrOverflow}, {"ask overflow", context.Background(), b, overA, 2, orderbook.ErrOverflow}} {
		t.Run(c.name, func(t *testing.T) {
			r, e := orderbook.Analyze(c.ctx, c.b, c.a, c.k)
			mustErrorIs(t, e, c.want)
			if r != nil {
				t.Fatal("partial result")
			}
		})
	}
}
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
				v.Mid.Num().SetInt64(0)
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
func TestCancellationEveryPoll(t *testing.T) {
	b, a := book(513, 769)
	baseline := &counting{Context: context.Background(), stop: 1000}
	r, e := orderbook.Analyze(baseline, b, a, 513)
	if e != nil || r == nil {
		t.Fatal(e)
	}
	if baseline.calls < 20 {
		t.Fatal(baseline.calls)
	}
	for i := 1; i <= baseline.calls; i++ {
		c := &counting{Context: context.Background(), stop: i}
		r, e := orderbook.Analyze(c, b, a, 513)
		mustErrorIs(t, e, context.Canceled)
		if r != nil || c.calls != i {
			t.Fatal(i, c.calls, r)
		}
	}
}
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
