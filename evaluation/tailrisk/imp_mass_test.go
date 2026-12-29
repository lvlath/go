// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test checks mathematical witnesses and signed integer boundaries.
// This file compares public reports against independent rational references.
package tailrisk_test

import (
	"math"
	"math/big"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// TestGolden anchors the hand-derived boundary-mass table independently of the oracles.
func TestGolden(t *testing.T) {
	cases := []struct {
		x           []int64
		l           tailrisk.Level
		r, m, c     int
		v           int64
		tail, bound string
		num, den    int64
	}{
		{[]int64{1, 2, 3, 10}, tailrisk.Level{Numerator: 5, Denominator: 8}, 3, 1, 1, 3, "12", "4", 23, 3},
		{[]int64{0, 0, 10, 10}, tailrisk.Level{Numerator: 3, Denominator: 4}, 3, 0, 2, 10, "4", "4", 10, 1},
		{[]int64{1, 2, 3, 10}, tailrisk.Level{Numerator: 1, Denominator: 2}, 2, 2, 1, 2, "4", "0", 13, 2},
		{[]int64{-9, -7, -2}, tailrisk.Level{Numerator: 1, Denominator: 2}, 2, 1, 1, -7, "3", "1", -11, 3},
		{[]int64{-5, 0, 0, 7, 7}, tailrisk.Level{Numerator: 2, Denominator: 5}, 2, 2, 2, 0, "15", "5", 14, 3},
	}
	for _, c := range cases {
		r := compute(t, c.x, c.l)
		checkRat(t, r, big.NewRat(c.num, c.den))
		if r.Rank != c.r || r.VaR != c.v || r.StrictlyWorse != c.m || r.Tied != c.c || r.TailMass != c.tail || r.BoundaryMass != c.bound {
			t.Fatalf("golden witness: %+v", r)
		}
	}
}

// TestExhaustive enumerates all 13,068 short-cohort and level combinations against both references.
func TestExhaustive(t *testing.T) {
	for n := 1; n <= 5; n++ {
		x := make([]int64, n)
		var visit func(int)
		visit = func(i int) {
			if i < n {
				for _, v := range []int64{-2, 0, 2} {
					x[i] = v
					visit(i + 1)
				}
				return
			}
			for b := uint32(2); b <= 9; b++ {
				for a := uint32(1); a < b; a++ {
					l := tailrisk.Level{Numerator: a, Denominator: b}
					r := compute(t, x, l)
					checkReference(t, r, expanded(x, l))
					checkReference(t, r, integrated(x, l))
					y := slices.Clone(x)
					slices.Sort(y)
					rank := (n*int(a) + int(b) - 1) / int(b)
					if r.Rank != rank || r.VaR != y[rank-1] {
						t.Fatalf("rank: %+v", r)
					}
				}
			}
		}
		visit(0)
	}
}

// TestExtremes protects signed endpoints, adjacent large integers and canonical positive zero.
func TestExtremes(t *testing.T) {
	for _, x := range [][]int64{{math.MinInt64}, {math.MaxInt64}, {math.MinInt64, math.MaxInt64, math.MaxInt64}, {1 << 53, 1<<53 + 1, 1<<53 + 2}, {0, 0, 0}, {math.MinInt64, math.MinInt64, math.MaxInt64}} {
		for _, l := range []tailrisk.Level{{Numerator: 1, Denominator: 2}, {Numerator: 4294967294, Denominator: 4294967295}, {Numerator: 1, Denominator: 4294967295}} {
			r := compute(t, x, l)
			checkReference(t, r, integrated(x, l))
			if r.ES == 0 && math.Signbit(r.ES) {
				t.Fatal("negative zero")
			}
		}
	}
}

// TestMetamorphic checks canonical fractions, permutations, replication and affine transformations.
func TestMetamorphic(t *testing.T) {
	x := []int64{7, -9, 2, 0, 7, 13, -1, 8, 4, 5, 2, 0}
	l := tailrisk.Level{Numerator: 19, Denominator: 20}
	r := compute(t, x, l)
	y := slices.Clone(x)
	slices.Reverse(y)
	if compute(t, y, tailrisk.Level{Numerator: 95, Denominator: 100}) != r {
		t.Fatal("canonical permutation")
	}
	d := compute(t, append(slices.Clone(x), x...), l)
	if d.VaR != r.VaR || d.ESNumerator != r.ESNumerator || d.ESDenominator != r.ESDenominator {
		t.Fatal("duplication")
	}
	for i := range y {
		y[i] = 2*y[i] + 3
	}
	s := compute(t, y, l)
	checkReference(t, s, integrated(y, l))
	if s.VaR != 2*r.VaR+3 || s.ES != 2*r.ES+3 {
		t.Fatal("affine")
	}
}

// TestLargeDenominators exercises the full uint32 level domain on deterministic
// mixed-sign and near-boundary samples with independent rational integration.
func TestLargeDenominators(t *testing.T) {
	levels := []tailrisk.Level{
		{Numerator: 1, Denominator: math.MaxUint32},
		{Numerator: math.MaxUint32 - 1, Denominator: math.MaxUint32},
		{Numerator: 2147483647, Denominator: 4294967291},
		{Numerator: 4000000000, Denominator: 4294967295},
	}
	values := []int64{math.MinInt64, math.MinInt64 + 1, -9007199254740993, -2, 0, 2, 9007199254740992, 9007199254740993, math.MaxInt64 - 1, math.MaxInt64}
	for n := 1; n <= 64; n++ {
		x := make([]int64, n)
		for i := range x {
			x[i] = values[(i*17+n*3+i*i)%len(values)]
		}
		for _, l := range levels {
			checkReference(t, compute(t, x, l), integrated(x, l))
		}
	}
}

// TestConfidenceMonotonicity checks exact ES ordering, not rounded comparisons.
func TestConfidenceMonotonicity(t *testing.T) {
	x := []int64{math.MinInt64, -5, 0, 0, 7, 7, 1 << 53, 1<<53 + 1, math.MaxInt64}
	var prev *big.Rat
	var last int64
	for a := uint32(1); a < 31; a++ {
		l := tailrisk.Level{Numerator: a, Denominator: 31}
		r := compute(t, x, l)
		w := integrated(x, l)
		checkReference(t, r, w)
		if prev != nil && (r.VaR < last || w.es.Cmp(prev) < 0) {
			t.Fatalf("monotonicity at %d/31", a)
		}
		prev, last = w.es, r.VaR
	}
}

// FuzzCompute uses bounded signed observations and the interval oracle.
func FuzzCompute(f *testing.F) {
	f.Add([]byte{0, 1, 255, 128, 127}, uint32(5), uint32(8))
	f.Add([]byte{2, 2, 0, 0}, uint32(3), uint32(4))
	f.Add([]byte{0}, uint32(1), uint32(math.MaxUint32))
	f.Fuzz(func(t *testing.T, data []byte, a, b uint32) {
		if len(data) == 0 || len(data) > 64 || a == 0 || a >= b {
			return
		}
		x := make([]int64, len(data))
		for i, v := range data {
			switch v {
			case 0:
				x[i] = math.MinInt64
			case 255:
				x[i] = math.MaxInt64
			default:
				x[i] = int64(int8(v))
			}
		}
		l := tailrisk.Level{Numerator: a, Denominator: b}
		checkReference(t, compute(t, x, l), integrated(x, l))
	})
}

// TestNearestEvenMidpoints checks independently known binary64 midpoint outcomes.
// Values are constructed as integer losses so the mathematical half-way value
// is not lost by computing an expected average in floating point.
func TestNearestEvenMidpoints(t *testing.T) {
	const base int64 = 1 << 53
	level := tailrisk.Level{Numerator: 1, Denominator: 2}
	for _, tc := range []struct {
		x    []int64
		num  int64
		want float64
	}{
		{[]int64{0, 0, base, base + 2}, base + 1, float64(base)},
		{[]int64{0, 0, base + 2, base + 4}, base + 3, float64(base + 4)},
		{[]int64{math.MinInt64, math.MinInt64, -base - 2, -base}, -base - 1, float64(-base)},
		{[]int64{math.MinInt64, math.MinInt64, -base - 4, -base - 2}, -base - 3, float64(-base - 4)},
	} {
		r := compute(t, tc.x, level)
		if r.ESNumerator != big.NewInt(tc.num).String() || r.ESDenominator != "1" || math.Float64bits(r.ES) != math.Float64bits(tc.want) {
			t.Fatalf("midpoint: %+v, want exact %d and rounded %.0f", r, tc.num, tc.want)
		}
		checkReference(t, r, integrated(tc.x, level))
	}
}

// TestExactZeroByCancellation checks a zero produced by signed arithmetic rather
// than by an all-zero input; the ES fraction and the positive-zero bit are fixed.
func TestExactZeroByCancellation(t *testing.T) {
	x := []int64{-10, -10, -3, 3}
	r := compute(t, x, tailrisk.Level{Numerator: 1, Denominator: 2})
	checkReference(t, r, integrated(x, tailrisk.Level{Numerator: 1, Denominator: 2}))
	if r.VaR != -10 || r.ESNumerator != "0" || r.ESDenominator != "1" || math.Float64bits(r.ES) != 0 {
		t.Fatalf("signed zero: %+v", r)
	}
}

// TestMergeChunkBoundaries crosses both power-of-two merge widths and the
// 256-element cancellation stride; a nonuniform input prevents a trivial sort.
func TestMergeChunkBoundaries(t *testing.T) {
	for _, n := range []int{1, 2, 3, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025} {
		x := make([]int64, n)
		for i := range x {
			x[i] = int64((i*71+19)%97 - 48)
		}
		for _, l := range []tailrisk.Level{{Numerator: 5, Denominator: 8}, {Numerator: math.MaxUint32 - 1, Denominator: math.MaxUint32}} {
			checkReference(t, compute(t, x, l), integrated(x, l))
		}
	}
}
