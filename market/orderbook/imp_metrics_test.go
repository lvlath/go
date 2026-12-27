// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook_test checks exact rational metrics through independent evidence.
// AI-Hints: no float conversion or production-equivalent oracle for wide-number assertions.
package orderbook_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/market/orderbook"
)

// TestWide checks wide arithmetic, exact cross products and prefix overflow.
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

// TestMirrorAndScale checks exact price reflection and uniform volume-scale invariance.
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

// FuzzSnapshot varies shapes and depth against an independent unit-lot oracle.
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

// TestWideIndependentDenominators uses unequal maximal-domain volumes.
// The exact expected numerators are independently checked through a spread identity.
func TestWideIndependentDenominators(t *testing.T) {
	b := orderbook.Level{PriceTick: 1, VolumeLots: math.MaxUint64}
	a := orderbook.Level{PriceTick: math.MaxInt64, VolumeLots: math.MaxUint64 - 1}
	r, e := orderbook.AnalyzeL1(context.Background(), b, a)
	if e != nil {
		t.Fatal(e)
	}
	m := metrics(t, r)
	if m.SpreadTicks != math.MaxInt64-1 {
		t.Fatal(m.SpreadTicks)
	}
	den := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 65), big.NewInt(3))
	cross(t, m.Imbalance, big.NewInt(1), den)
	// M=(MaxInt64+1)/2=2^62, and W=M+S*I/2 for L1 only.
	cross(t, m.Mid, new(big.Int).Lsh(big.NewInt(1), 62), big.NewInt(1))
	expected := new(big.Rat).Add(m.Mid, new(big.Rat).Quo(new(big.Rat).Mul(big.NewRat(m.SpreadTicks, 1), big.NewRat(1, 1)), new(big.Rat).SetInt(new(big.Int).Lsh(new(big.Int).Set(den), 1))))
	if m.WeightedMid.Cmp(expected) != 0 {
		t.Fatalf("weighted %v want %v", m.WeightedMid, expected)
	}
	// Reverse volume asymmetry to exercise signed differences with a 65-bit denominator.
	b.VolumeLots, a.VolumeLots = a.VolumeLots, b.VolumeLots
	r, e = orderbook.AnalyzeL1(context.Background(), b, a)
	if e != nil {
		t.Fatal(e)
	}
	cross(t, metrics(t, r).Imbalance, big.NewInt(-1), den)
}

// FuzzIrregularLots varies actual tick gaps and quantities, not just book shape.
// A bounded unit-lot oracle is independent of the wide production products.
func FuzzIrregularLots(f *testing.F) {
	f.Add([]byte{3, 7, 1, 11, 0, 4, 8, 13, 27, 91}, uint8(5))
	f.Add([]byte{255, 1, 0, 13, 7, 9}, uint8(1))
	f.Add([]byte{0}, uint8(0))
	f.Fuzz(func(t *testing.T, data []byte, depth uint8) {
		if len(data) == 0 {
			return
		}
		n, m := 1+int(data[0]%16), 1+int(data[len(data)-1]%20)
		b, a := make([]orderbook.Level, n), make([]orderbook.Level, m)
		bp, ap := int64(1000), int64(1001)
		for i := range b {
			v := data[i%len(data)]
			b[i] = orderbook.Level{PriceTick: bp, VolumeLots: 1 + uint64(v%17)}
			bp -= 1 + int64(v%9)
		}
		for i := range a {
			v := data[(i+1)%len(data)]
			a[i] = orderbook.Level{PriceTick: ap, VolumeLots: 1 + uint64(v%19)}
			ap += 1 + int64(v%11)
		}
		k := 1 + int(depth)%min(n, m)
		r := analyze(t, b, a, k)
		got := metrics(t, r)
		w, i := unitOracle(b, a, k)
		if got.WeightedMid.Cmp(w) != 0 || got.Imbalance.Cmp(i) != 0 {
			t.Fatal(got, w, i)
		}
		if got.BidCount != n || got.AskCount != m || got.Depth != k {
			t.Fatal(got)
		}
		if got.Mid.Cmp(big.NewRat(b[0].PriceTick+a[0].PriceTick, 2)) != 0 {
			t.Fatal(got.Mid)
		}
		// Any zero-lot tail is rejected even if the selected feature excludes it.
		a[m-1].VolumeLots = 0
		mustReject(t, context.Background(), b, a, k, orderbook.ErrVolume)
	})
}

// TestPrefixBoundaryAndTailUnconstrained distinguishes a maximum admitted prefix
// from an unrepresentable full-side total that lies outside the selected feature.
func TestPrefixBoundaryAndTailUnconstrained(t *testing.T) {
	b := []orderbook.Level{{PriceTick: 100, VolumeLots: math.MaxUint64 - 1}, {PriceTick: 99, VolumeLots: 1}, {PriceTick: 97, VolumeLots: math.MaxUint64}}
	a := []orderbook.Level{{PriceTick: 101, VolumeLots: math.MaxUint64 - 1}, {PriceTick: 102, VolumeLots: 1}, {PriceTick: 105, VolumeLots: math.MaxUint64}}
	r := analyze(t, b, a, 2)
	m := metrics(t, r)
	if m.BidLots != math.MaxUint64 || m.AskLots != math.MaxUint64 {
		t.Fatal(m)
	}
	if m.Imbalance.Num().Sign() != 0 || m.Imbalance.Denom().Cmp(big.NewInt(1)) != 0 {
		t.Fatal(m.Imbalance)
	}
	x, e := r.Bid(2)
	if e != nil || x != b[2] {
		t.Fatal(x, e)
	}
	x, e = r.Ask(2)
	if e != nil || x != a[2] {
		t.Fatal(x, e)
	}
	// Both sides overflow at K=3; the bid prefix is tested first.
	mustReject(t, context.Background(), b, a, 3, orderbook.ErrOverflow)
	// Independently force only ask overflow to exercise the second prefix at the boundary.
	b[0].VolumeLots = 1
	b[2].VolumeLots = 1
	mustReject(t, context.Background(), b, a, 3, orderbook.ErrOverflow)
	// A valid equal-value pair still owns independent rational objects.
	if m.Mid == m.WeightedMid || m.Mid == m.Imbalance || m.WeightedMid == m.Imbalance {
		t.Fatal("shared rational pointers")
	}
	before := new(big.Rat).Set(m.WeightedMid)
	m.Mid.Num().SetInt64(0)
	if m.WeightedMid.Cmp(before) != 0 {
		t.Fatal("shared rational backing storage")
	}
}

// TestWideNearMaxUnequalLots requires a 128-bit intermediate without relying on
// a common volume factor that could conceal a narrowing bug in the weighted mean.
func TestWideNearMaxUnequalLots(t *testing.T) {
	b := orderbook.Level{PriceTick: math.MaxInt64 - 1, VolumeLots: math.MaxUint64}
	a := orderbook.Level{PriceTick: math.MaxInt64, VolumeLots: math.MaxUint64 - 1}
	r, e := orderbook.AnalyzeL1(context.Background(), b, a)
	if e != nil {
		t.Fatal(e)
	}
	m := metrics(t, r)
	// W=b+u/(u+v) because the spread is exactly one tick.
	den := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 65), big.NewInt(3))
	u := new(big.Int).SetUint64(math.MaxUint64)
	n := new(big.Int).Add(new(big.Int).Mul(big.NewInt(math.MaxInt64-1), den), u)
	if n.BitLen() != 128 || den.BitLen() != 65 {
		t.Fatal("invalid extreme fixture")
	}
	cross(t, m.WeightedMid, n, den)
	cross(t, m.Imbalance, big.NewInt(1), den)
}
