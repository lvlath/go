// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test verifies binary64 morphology against an independent rational reference.
// This file covers exhaustive small grids, deterministic exponent diversity and fuzz input bits.
// AI-Hints: no reuse of certified subtraction, limb arithmetic, or quotient rounding.

package candleshape_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/market/candleshape"
)

// TestCandleshape_BigRatOracle enumerates every admitted integer OHLC quadruple on [-8,8].
// Both temporal directions and all degenerate boundaries are checked bit for bit.
func TestCandleshape_BigRatOracle(t *testing.T) {
	for l := -8; l <= 8; l++ {
		for h := l; h <= 8; h++ {
			for o := l; o <= h; o++ {
				for c := l; c <= h; c++ {
					b := candleshape.Bar{Open: float64(o), High: float64(h), Low: float64(l), Close: float64(c)}
					mustEqualShape(t, mustDescribe(t, b), ratOracle(b))
				}
			}
		}
	}
}

// TestCandleshape_FullBinary64Oracle compares deterministic full-bit-pattern samples with rational arithmetic.
// It also checks ratio bounds, the published sum error and endpoint-swap invariance.
func TestCandleshape_FullBinary64Oracle(t *testing.T) {
	for i, b := range randomBars(12000) {
		got := mustDescribe(t, b)
		want := ratOracle(b)
		if got != want || math.Signbit(got.Body) || math.Signbit(got.Upper) || math.Signbit(got.Lower) {
			t.Logf("case %d: bar=%+v", i, b)
			mustEqualShape(t, got, want)
		}
		if got.Defined {
			if got.Body < 0 || got.Body > 1 || got.Upper < 0 || got.Upper > 1 || got.Lower < 0 || got.Lower > 1 {
				t.Fatalf("out of range: %+v", got)
			}
			if math.Abs((got.Body+got.Upper+got.Lower)-1) > 2*(math.Nextafter(1, 2)-1) {
				t.Fatalf("sum: %+v", got)
			}
		}
		b.Open, b.Close = b.Close, b.Open
		want.Direction = -want.Direction
		mustEqualShape(t, mustDescribe(t, b), want)
	}
}

// TestCandleshape_ScaleEquivariance checks invariance under exact powers of two.
// Every scaled endpoint remains representable, so the test does not conflate input rounding with ratio rounding.
func TestCandleshape_ScaleEquivariance(t *testing.T) {
	for _, b := range []candleshape.Bar{
		{Open: 10, High: 15, Low: 5, Close: 12},
		{Open: -3, High: 17, Low: -19, Close: -11},
		{Open: 1, High: 5, Low: -2, Close: math.Ldexp(1, -53)},
	} {
		want := mustDescribe(t, b)
		for _, k := range []int{-900, -100, 0, 100, 900} {
			scaled := candleshape.Bar{Open: math.Ldexp(b.Open, k), High: math.Ldexp(b.High, k), Low: math.Ldexp(b.Low, k), Close: math.Ldexp(b.Close, k)}
			mustEqualShape(t, mustDescribe(t, scaled), want)
		}
	}
}

// FuzzDescribe_BigRat generates valid OHLC orderings from arbitrary finite bit patterns.
// Nonfinite inputs are rejected by the generator; explicit admission tests cover them separately.
func FuzzDescribe_BigRat(f *testing.F) {
	for _, b := range []candleshape.Bar{
		{Open: 10, High: 15, Low: 5, Close: 12},
		{Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64},
		{Open: 0, High: 2, Low: 0, Close: 3 * math.SmallestNonzeroFloat64},
		{Open: -1, High: 1, Low: -1, Close: math.Ldexp(1, -53)},
		{Open: math.Copysign(0, -1), High: 0, Low: 0, Close: 0},
	} {
		f.Add(math.Float64bits(b.Open), math.Float64bits(b.High), math.Float64bits(b.Low), math.Float64bits(b.Close), false)
	}
	f.Fuzz(func(t *testing.T, a, b, c, d uint64, bearish bool) {
		bar, ok := orderedBar([4]float64{math.Float64frombits(a), math.Float64frombits(b), math.Float64frombits(c), math.Float64frombits(d)}, bearish)
		if !ok {
			t.Skip("nonfinite seed")
		}
		mustEqualShape(t, mustDescribe(t, bar), ratOracle(bar))
	})
}

// TestCandleshape_ExponentAndShadowOracle probes hard exponent gaps and both shadow positions.
// Reflection changes upper/lower roles without changing Body; the rational oracle supplies the expected bits.
func TestCandleshape_ExponentAndShadowOracle(t *testing.T) {
	for _, k := range []int{-1074, -1073, -1023, -1022, -1000, -512, -65, -64, -63, -53, -52, -1, 0, 1, 52, 53, 63, 64, 65, 512, 970, 1022, 1023} {
		x := math.Ldexp(1, k)
		// Adjacent representable numbers exercise exponent transitions and limb boundaries.
		next := math.Nextafter(x, math.Inf(1))
		prev := math.Nextafter(x, 0)
		for _, b := range []candleshape.Bar{
			{Open: prev, High: next, Low: 0, Close: x},
			{Open: -x, High: next, Low: -next, Close: prev},
			{Open: prev, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: next},
			{Open: x, High: math.MaxFloat64, Low: 0, Close: x},
		} {
			want := ratOracle(b)
			mustEqualShape(t, mustDescribe(t, b), want)
			reflected := candleshape.Bar{Open: -b.Open, High: -b.Low, Low: -b.High, Close: -b.Close}
			want.Upper, want.Lower = want.Lower, want.Upper
			want.Direction = -want.Direction
			mustEqualShape(t, mustDescribe(t, reflected), want)
			mustEqualShape(t, ratOracle(reflected), want)
		}
	}
}
