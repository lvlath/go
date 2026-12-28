// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test verifies public exact attribution contracts.
// Independent witnesses and workload data avoid implementation-dependent assertions.
package impact_test

import (
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/market/impact"
)

// TestGolden fixes the independently calculated mixed-population rational witness.
// The unequal denominators make accidental substitution of CostAll detectable.
func TestGolden(t *testing.T) {
	o, f, p := fixture()
	r := measure(t, o, f, p)
	if r.FilledLots != 5 || r.RemainingLots != 1 || r.MatchedLots != 3 || r.PendingLots != 1 || r.MissingLots != 1 {
		t.Fatal(r)
	}
	for i, w := range []string{"7/5", "1/3", "4/3", "1"} {
		equalRat(t, []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched}[i], w)
	}
	for i, w := range []impact.Status{impact.Matched, impact.Matched, impact.Missing, impact.Pending} {
		v, e := r.At(i)
		if e != nil || v.Status != w || v.Index != i || v.Sequence != f[i].Sequence || v.Lots != f[i].Lots || v.DueNS != f[i].EventNS+p.HorizonNS {
			t.Fatal(v, e)
		}
		if w != impact.Matched && (v.Move != nil || v.Markout != nil) {
			t.Fatal(v)
		}
	}
	if new(big.Rat).Add(r.CostMatched, r.MarkoutMatched).Cmp(r.MoveMatched) != 0 || new(big.Rat).Add(r.CostAll, r.MarkoutMatched).Cmp(r.MoveMatched) == 0 {
		t.Fatal("population identity")
	}
}

// TestOracleAndTransforms checks exact independent arithmetic and invariance.
func TestOracleAndTransforms(t *testing.T) {
	for _, side := range []impact.Side{impact.Buy, impact.Sell} {
		for _, shift := range []int64{0, 1000} {
			for _, scale := range []uint64{1, 2} {
				o, f, p := fixture()
				o.Side = side
				o.Lots *= scale
				o.Reference.BidTick += shift
				o.Reference.AskTick += shift
				for i := range f {
					f[i].Lots *= scale
					f[i].PriceTick += shift
					if f[i].HasMark {
						f[i].Mark.BidTick += shift
						f[i].Mark.AskTick += shift
					}
				}
				r := measure(t, o, f, p)
				w := oracle(o, f)
				for i, v := range []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched} {
					if v.Cmp(w[i]) != 0 {
						t.Fatal(i, v, w[i])
					}
				}
			}
		}
	}
}

// TestExtreme guards wide ticks and maximum unsigned lot weights.
func TestExtreme(t *testing.T) {
	o := impact.Order{Side: impact.Buy, Lots: math.MaxUint64, Reference: quote(0, 1, 2)}
	f := []impact.Fill{{Sequence: 1, PriceTick: math.MaxInt64, Lots: math.MaxUint64, HasMark: true, Mark: quote(1, math.MaxInt64-1, math.MaxInt64)}}
	r := measure(t, o, f, impact.Options{HorizonNS: 1, CutNS: 1})
	equalRat(t, r.CostAll, "18446744073709551611/2")
	equalRat(t, r.MarkoutMatched, "-1/2")
	var n, d big.Int
	n.SetUint64(math.MaxUint64)
	d.Lsh(&n, 1)
	expected := new(big.Int).Mul(big.NewInt(0).SetUint64(18446744073709551611), &n)
	if new(big.Rat).Mul(r.CostAll, new(big.Rat).SetInt(&d)).Cmp(new(big.Rat).SetInt(expected)) != 0 {
		t.Fatal("wide product")
	}
}

// TestOwnership checks nil and indexed access plus mutation isolation.
func TestOwnership(t *testing.T) {
	o, f, p := fixture()
	r := measure(t, o, f, p)
	a, _ := r.At(0)
	a.Cost.SetInt64(999)
	a.Move.SetInt64(999)
	a.Markout.SetInt64(999)
	f[0] = impact.Fill{}
	equalRat(t, r.Rows[0].Cost, "1")
	equalRat(t, r.Rows[0].Move, "3")
	equalRat(t, r.Rows[0].Markout, "2")
	equalRat(t, r.CostAll, "7/5")
	for _, i := range []int{-1, 4} {
		v, e := r.At(i)
		if v != (impact.Row{}) || !errors.Is(e, impact.ErrIndex) {
			t.Fatal(v, e)
		}
	}
	var nilR *impact.Result
	v, e := nilR.At(0)
	if v != (impact.Row{}) || !errors.Is(e, impact.ErrNilResult) {
		t.Fatal(v, e)
	}
}

// TestEmptyZero distinguishes an absent population from a defined zero.
func TestEmptyZero(t *testing.T) {
	o, _, p := fixture()
	r := measure(t, o, []impact.Fill{}, p)
	if r.Rows != nil || r.FilledLots != 0 || r.RemainingLots != o.Lots || r.CostAll != nil || r.CostMatched != nil || r.MoveMatched != nil || r.MarkoutMatched != nil {
		t.Fatal(r)
	}
	f := []impact.Fill{{Sequence: 1, EventNS: 10, AvailableNS: 10, PriceTick: 100, Lots: 1, HasMark: true, Mark: quote(20, 99, 101)}}
	r = measure(t, o, f, p)
	for _, v := range []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched} {
		equalRat(t, v, "0")
	}
}

// TestWideDenominatorNotReducedAway requires a reduced 65-bit denominator.
func TestWideDenominatorNotReducedAway(t *testing.T) {
	o := impact.Order{Side: impact.Buy, Lots: math.MaxUint64, Reference: quote(0, 99, 100)}
	f := []impact.Fill{{Sequence: 1, PriceTick: 100, Lots: 1}, {Sequence: 2, PriceTick: 99, Lots: math.MaxUint64 - 1}}
	r := measure(t, o, f, impact.Options{HorizonNS: 1, CutNS: 1})
	equalRat(t, r.CostAll, "-18446744073709551613/36893488147419103230")
	if r.CostAll.Denom().BitLen() != 65 {
		t.Fatal(r.CostAll)
	}
}
