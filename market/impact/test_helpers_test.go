// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package impact_test

import (
	"context"
	"github.com/lvlath/go/market/impact"
	"math/big"
	"testing"
)

func quote(t, b, a int64) impact.Quote {
	return impact.Quote{EventNS: t, AvailableNS: t, BidTick: b, AskTick: a}
}
func fixture() (impact.Order, []impact.Fill, impact.Options) {
	return impact.Order{Side: impact.Buy, Lots: 6, DecisionNS: 10, Reference: quote(10, 99, 101)}, []impact.Fill{
		{Sequence: 1, EventNS: 11, AvailableNS: 12, PriceTick: 101, Lots: 2, HasMark: true, Mark: quote(21, 102, 104)},
		{Sequence: 2, EventNS: 15, AvailableNS: 16, PriceTick: 99, Lots: 1, HasMark: true, Mark: quote(25, 97, 99)},
		{Sequence: 3, EventNS: 18, AvailableNS: 19, PriceTick: 102, Lots: 1},
		{Sequence: 4, EventNS: 22, AvailableNS: 23, PriceTick: 104, Lots: 1},
	}, impact.Options{HorizonNS: 10, MaxAgeNS: 2, CutNS: 30}
}
func measure(t *testing.T, o impact.Order, f []impact.Fill, p impact.Options) *impact.Result {
	t.Helper()
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		t.Fatal(e)
	}
	return r
}
func equalRat(t *testing.T, r *big.Rat, w string) {
	t.Helper()
	if w == "nil" {
		if r != nil {
			t.Fatalf("want nil, got %v", r)
		}
		return
	}
	if r == nil || r.RatString() != w {
		t.Fatalf("got %v want %s", r, w)
	}
}

// oracle expands bounded quantities one lot at a time, using rational prices directly.
func oracle(o impact.Order, f []impact.Fill) [4]*big.Rat {
	mid := func(q impact.Quote) *big.Rat {
		return new(big.Rat).Quo(new(big.Rat).Add(big.NewRat(q.BidTick, 1), big.NewRat(q.AskTick, 1)), big.NewRat(2, 1))
	}
	ref := mid(o.Reference)
	var sums [4]big.Rat
	var counts [4]int64
	for _, v := range f {
		p := big.NewRat(v.PriceTick, 1)
		c := new(big.Rat).Sub(p, ref)
		if o.Side == impact.Sell {
			c.Neg(c)
		}
		for j := uint64(0); j < v.Lots; j++ {
			sums[0].Add(&sums[0], c)
			counts[0]++
			if v.HasMark {
				m := new(big.Rat).Sub(mid(v.Mark), ref)
				k := new(big.Rat).Sub(mid(v.Mark), p)
				if o.Side == impact.Sell {
					m.Neg(m)
					k.Neg(k)
				}
				for i, x := range []*big.Rat{c, m, k} {
					sums[i+1].Add(&sums[i+1], x)
					counts[i+1]++
				}
			}
		}
	}
	var result [4]*big.Rat
	for i, n := range counts {
		if n > 0 {
			result[i] = new(big.Rat).Quo(&sums[i], big.NewRat(n, 1))
		}
	}
	return result
}
func many(n int, mode int) (impact.Order, []impact.Fill, impact.Options) {
	o := impact.Order{Side: impact.Buy, Lots: uint64(n) + 1, Reference: quote(0, 99, 101)}
	p := impact.Options{HorizonNS: 10, CutNS: int64(n) + 20}
	f := make([]impact.Fill, n)
	for i := range f {
		e := int64(i + 1)
		f[i] = impact.Fill{Sequence: uint64(i + 1), EventNS: e, AvailableNS: e, PriceTick: 101, Lots: 1}
		if mode == 0 || mode == 1 && i%2 == 0 {
			f[i].HasMark = true
			f[i].Mark = quote(e+10, 102, 104)
		}
	}
	return o, f, p
}
