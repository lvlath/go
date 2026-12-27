// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package orderbook_test

import (
	"context"
	"errors"
	"github.com/lvlath/go/market/orderbook"
	"math"
	"math/big"
	"testing"
)

func TestWide(t *testing.T) {
	b := []orderbook.Level{{PriceTick: math.MaxInt64 - 1, VolumeLots: math.MaxUint64}}
	a := []orderbook.Level{{PriceTick: math.MaxInt64, VolumeLots: math.MaxUint64}}
	m := metrics(t, analyze(t, b, a, 1))
	n := new(big.Int).Lsh(big.NewInt(math.MaxInt64), 1)
	n.Sub(n, big.NewInt(1))
	cross(t, m.Mid, n, big.NewInt(2))
	cross(t, m.WeightedMid, n, big.NewInt(2))
	rat(t, m.Imbalance, "0")
	a[0].VolumeLots = 1
	m = metrics(t, analyze(t, b, a, 1))
	cross(t, m.WeightedMid, new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(math.MaxInt64), 64), big.NewInt(1)), new(big.Int).Lsh(big.NewInt(1), 64))
	rat(t, m.Imbalance, "9223372036854775807/9223372036854775808")
	b = []orderbook.Level{{PriceTick: 100, VolumeLots: math.MaxUint64}, {PriceTick: 99, VolumeLots: 1}}
	a = []orderbook.Level{{PriceTick: 101, VolumeLots: 1}, {PriceTick: 102, VolumeLots: 1}}
	analyze(t, b, a, 1)
	r, e := orderbook.Analyze(context.Background(), b, a, 2)
	mustErrorIs(t, e, orderbook.ErrOverflow)
	if r != nil {
		t.Fatal(r)
	}
}
func TestMirrorAndScale(t *testing.T) {
	b, a := book(17, 23)
	m := metrics(t, analyze(t, b, a, 12))
	mb := make([]orderbook.Level, len(a))
	ma := make([]orderbook.Level, len(b))
	for i, l := range a {
		mb[i] = orderbook.Level{PriceTick: 400000 - l.PriceTick, VolumeLots: l.VolumeLots}
	}
	for i, l := range b {
		ma[i] = orderbook.Level{PriceTick: 400000 - l.PriceTick, VolumeLots: l.VolumeLots}
	}
	v := metrics(t, analyze(t, mb, ma, 12))
	if v.SpreadTicks != m.SpreadTicks || v.Imbalance.Cmp(new(big.Rat).Neg(m.Imbalance)) != 0 || v.WeightedMid.Cmp(new(big.Rat).Sub(big.NewRat(400000, 1), m.WeightedMid)) != 0 || v.Mid.Cmp(new(big.Rat).Sub(big.NewRat(400000, 1), m.Mid)) != 0 {
		t.Fatal(v)
	}
	for i := range b {
		b[i].VolumeLots *= 11
	}
	for i := range a {
		a[i].VolumeLots *= 11
	}
	v = metrics(t, analyze(t, b, a, 12))
	if v.Mid.Cmp(m.Mid) != 0 || v.WeightedMid.Cmp(m.WeightedMid) != 0 || v.Imbalance.Cmp(m.Imbalance) != 0 {
		t.Fatal(v)
	}
}
func FuzzSnapshot(f *testing.F) {
	f.Add(uint8(12), uint8(21), uint8(3), false)
	f.Add(uint8(2), uint8(1), uint8(7), true)
	f.Add(uint8(0), uint8(0), uint8(0), false)
	f.Fuzz(func(t *testing.T, nb, na, depth uint8, invalid bool) {
		b, a := book(int(nb%32)+1, int(na%32)+1)
		k := int(depth)%min(len(b), len(a)) + 1
		if invalid {
			a[len(a)-1].VolumeLots = 0
			r, e := orderbook.Analyze(context.Background(), b, a, k)
			if r != nil || !errors.Is(e, orderbook.ErrVolume) {
				t.Fatal(r, e)
			}
			return
		}
		r := analyze(t, b, a, k)
		m := metrics(t, r)
		w, i := unitOracle(b, a, k)
		if m.WeightedMid.Cmp(w) != 0 || m.Imbalance.Cmp(i) != 0 || m.Mid.Cmp(big.NewRat(b[0].PriceTick+a[0].PriceTick, 2)) != 0 {
			t.Fatal(m, w, i)
		}
		for j, l := range b {
			x, e := r.Bid(j)
			if e != nil || x != l {
				t.Fatal(j, x, e)
			}
		}
		for j, l := range a {
			x, e := r.Ask(j)
			if e != nil || x != l {
				t.Fatal(j, x, e)
			}
		}
	})
}
