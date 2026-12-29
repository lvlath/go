// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv_test verifies independent rounding and wide numerical boundaries.
// This file exercises public Compute through exact rational comparisons.
package rv_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/econometrics/rv"
)

// TestExact checks direct edge vectors, signed zeros, subnormals and wide finite products.
func TestExact(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	for _, r := range [][]rv.Observation{grid(s, 0, s, s), grid(0, 0, 0), grid(1, 1, 1), grid(1, -2, 0, 3), grid(3, 4, 0), grid(math.Ldexp(1, -537), math.Ldexp(1, -538)), grid(math.Copysign(0, -1), 0), grid(math.Ldexp(1, 511), math.Ldexp(1, 511))} {
		for w := 2; w <= len(r); w++ {
			v := run(t, r, w)
			oracle(t, r, w, v.Points)
		}
	}
	v := run(t, grid(s, 0), 2)
	if v.Points[1].Variance != 0 || v.Points[1].Volatility != s {
		t.Fatal(v.Points[1])
	}
	v = run(t, grid(math.MaxFloat64, 0), math.MaxInt)
	oracle(t, grid(math.MaxFloat64, 0), math.MaxInt, v.Points)
	x := math.Ldexp(1, 511)
	_, e := rv.Compute(context.Background(), grid(x, x, x, x, x, x), rv.Options{CadenceNS: 1, Window: 6})
	if !errors.Is(e, rv.ErrOverflow) {
		t.Fatal(e)
	}
}

// TestRandomOracle compares deterministic mixed-exponent windows against independent rational reconstruction.
func TestRandomOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(88))
	r := make([]rv.Observation, 160)
	for i := range r {
		r[i] = rv.Observation{EndNS: int64(i + 1), LogReturn: math.Ldexp(rng.Float64()-.5, rng.Intn(1500)-1050), Valid: i%19 != 0, Reset: i%23 == 0}
	}
	for _, w := range []int{2, 3, 12, 31} {
		oracle(t, r, w, run(t, r, w).Points)
	}
}

// TestMidpoints constructs exact squared roots at adjacent binary64 midpoints.
// (1+2^-53)^2 = 1+2^-52+2^-106, all expressible as squares of returns.
func TestMidpoints(t *testing.T) {
	a, b := math.Ldexp(1, -26), math.Ldexp(1, -53)
	for _, tc := range []struct {
		xs   []float64
		bits uint64
	}{{[]float64{1, a, b}, math.Float64bits(1)}, {[]float64{1, a, a, a, 3 * b}, math.Float64bits(1) + 2}} {
		rows := grid(tc.xs...)
		p := run(t, rows, len(rows)).Points
		oracle(t, rows, len(rows), p)
		if math.Float64bits(p[len(p)-1].Volatility) != tc.bits {
			t.Fatal(p)
		}
	}
}

// TestPublicationOrder distinguishes an overflowing bipower from an overflowing variance.
func TestPublicationOrder(t *testing.T) {
	x := math.Ldexp(.95, 511)
	rows := grid(x, x, x, x)
	v, e := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: 1, Window: 4})
	if v != nil || !errors.Is(e, rv.ErrOverflow) || e.Error() != "rv: row 3 field Bipower: rv: unrepresentable publication" {
		t.Fatal(v, e)
	}
	y := math.Ldexp(1, 511)
	v, e = rv.Compute(context.Background(), grid(y, y, y, y), rv.Options{CadenceNS: 1, Window: 4})
	if v != nil || !errors.Is(e, rv.ErrOverflow) || e.Error() != "rv: row 3 field Variance: rv: unrepresentable publication" {
		t.Fatal(v, e)
	}
}

// TestPowerOfTwo verifies the exact linear/quadratic scaling law inside the normal finite range.
func TestPowerOfTwo(t *testing.T) {
	r := grid(.001, -.002, .003, .004, -.005, 0, .006)
	v := run(t, r, 3)
	for i := range r {
		r[i].LogReturn = math.Ldexp(r[i].LogReturn, 4)
	}
	q := run(t, r, 3)
	for i, p := range v.Points {
		got := q.Points[i]
		if got.Variance != math.Ldexp(p.Variance, 8) || got.Bipower != math.Ldexp(p.Bipower, 8) || got.PositiveExcess != math.Ldexp(p.PositiveExcess, 8) || got.Volatility != math.Ldexp(p.Volatility, 4) {
			t.Fatal(i, p, got)
		}
	}
}

// TestRationalUnderflowMidpoints distinguishes a true tie from the next cell.
func TestRationalUnderflowMidpoints(t *testing.T) {
	x := math.Ldexp(1, -538)
	s := math.SmallestNonzeroFloat64
	for _, tc := range []struct {
		xs   []float64
		want float64
	}{{[]float64{x, x}, 0}, {[]float64{x, x, x}, s}, {[]float64{x, x, x, x, x, x}, 2 * s}} {
		rows := grid(tc.xs...)
		v := run(t, rows, len(rows))
		oracle(t, rows, len(rows), v.Points)
		if math.Float64bits(v.Points[len(rows)-1].Variance) != math.Float64bits(tc.want) {
			t.Fatal(v.Points)
		}
	}
}

// TestRootBinadeBoundaries checks the exact root on both sides of every representable
// power-of-two boundary admitted by the Variance-first publication law.
// A zero second return makes the independently known root equal to abs(x),
// while the rational oracle also checks all three other published statistics.
func TestRootBinadeBoundaries(t *testing.T) {
	const (
		minRootExponent = -1074 // The smallest positive binary64 return.
		maxRootExponent = 511   // The next power, 2^512, has an overflowing square.
	)
	for exponent := minRootExponent; exponent <= maxRootExponent; exponent++ {
		center := math.Ldexp(1, exponent)
		// Adjacent codes exercise subnormal binades, exact powers and the first
		// normal significand after each transition without relying on the kernel.
		for _, x := range []float64{math.Nextafter(center, 0), center, math.Nextafter(center, math.Inf(1))} {
			rows := grid(-x, 0)
			result := run(t, rows, 2)
			oracle(t, rows, 2, result.Points)
			if got := math.Float64bits(result.Points[1].Volatility); got != math.Float64bits(x) {
				t.Fatalf("exponent=%d return=%x root=%x", exponent, math.Float64bits(x), got)
			}
		}
	}
}

// TestBipowerSubnormalTies constructs exact half-ULP bipower values. At scale
// 2^-1026, B/minSubnormal equals the odd numerator of c divided by two.
// Tripling that product reverses the parity of the lower neighboring code.
func TestBipowerSubnormalTies(t *testing.T) {
	x := math.Ldexp(1, -513)
	for _, tc := range []struct {
		multiplier float64
		bits       uint64
	}{
		{1, 442139859501778},
		{3, 1326419578505332},
	} {
		rows := grid(x, tc.multiplier*x)
		result := run(t, rows, 2)
		oracle(t, rows, 2, result.Points)
		if got := math.Float64bits(result.Points[1].Bipower); got != tc.bits {
			t.Fatalf("multiplier=%g bipower bits=%x want=%x", tc.multiplier, got, tc.bits)
		}
	}
}

// TestExcessIndependentRounding locks the case where published A and B are
// equal but their exact difference is strictly positive and representable.
func TestExcessIndependentRounding(t *testing.T) {
	rows := grid(1, 0x1.c635c394f7663p-1, 1)
	result := run(t, rows, 3)
	oracle(t, rows, 3, result.Points)
	point := result.Points[2]
	if point.Variance != point.Bipower || point.PositiveExcess != 0x1.78195479f6929p-54 {
		t.Fatalf("independent difference lost: %+v", point)
	}
}

// TestVarianceOverflowMidpoint tests the exact round-to-infinity boundary,
// not simply the largest finite input squared. The threshold is 2^1024-2^970.
func TestVarianceOverflowMidpoint(t *testing.T) {
	// Each even power is one square; an odd power is the sum of two equal
	// squares. Separating all nonzero returns by zeros makes C exactly zero.
	base := squaredPowerFixture(971, 1023)
	below := append(append([]float64(nil), base...), squaredPowerFixture(969, 969)...)
	rows := grid(below...)
	result := run(t, rows, len(rows))
	oracle(t, rows, len(rows), result.Points)
	if result.Points[len(rows)-1].Variance != math.MaxFloat64 {
		t.Fatal("exact value above MaxFloat64 but below midpoint must round finite")
	}
	at := append(append([]float64(nil), base...), squaredPowerFixture(970, 970)...)
	rows = grid(at...)
	result, err := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: 1, Window: len(rows)})
	mustErrorIs(t, err, rv.ErrOverflow)
	mustNilState(t, result, true, "variance overflow midpoint")
	mustEqualString(t, err.Error(), fmt.Sprintf("rv: row %d field Variance: rv: unrepresentable publication", len(rows)-1), "overflow witness")
}

// FuzzExactPublicGrid compares arbitrary finite signed binary64 payloads to the
// independent rational oracle. Exponents are bounded to keep every ready A/B
// finite; the separate overflow tests cover the deliberately excluded range.
func FuzzExactPublicGrid(f *testing.F) {
	f.Add(uint64(1), uint64(0), uint64(0x3ff0000000000000), uint8(2))
	f.Add(uint64(0x0010000000000000), uint64(0x8000000000000000), uint64(0x5fefffffffffffff), uint8(3))
	f.Fuzz(func(t *testing.T, a, b, c uint64, flags uint8) {
		// Clear high exponent codes by mapping only their exponent to <= 1500;
		// leave sign and all fraction bits untouched, including subnormal payloads.
		finite := func(bits uint64) float64 {
			const fractionAndSign = uint64(0x800fffffffffffff)
			exponent := ((bits >> 52) & 0x7ff) % 1501
			return math.Float64frombits((bits & fractionAndSign) | (exponent << 52))
		}
		rows := grid(finite(a), finite(b), finite(c), finite(a), finite(b), finite(c))
		rows[2].Reset = flags&1 != 0
		rows[3].Valid = flags&2 == 0
		if !rows[3].Valid {
			rows[3].LogReturn = math.NaN()
		}
		w := 2 + int(flags>>2)%5
		oracle(t, rows, w, run(t, rows, w).Points)
	})
}

// TestFixedCoefficientScale certifies the dyadic numerator independently through
// public Bipower, including both cancellation of low bits and subnormal output.
// For two equal powers of two, C is one exact square and B=c*C.
func TestFixedCoefficientScale(t *testing.T) {
	const coefficient = 0x1.921fb54442d18p+0
	for _, exponent := range []int{-537, -536, -513, -511, -400, -1, 0, 1, 400, 510, 511} {
		x := math.Ldexp(1, exponent)
		rows := grid(x, -x)
		result := run(t, rows, 2)
		oracle(t, rows, 2, result.Points)
		// Ldexp multiplies the exact binary64 coefficient by a power of two;
		// unlike r*r*c in float64, it does not round the intermediate product.
		want := math.Ldexp(coefficient, 2*exponent)
		if got := result.Points[1].Bipower; math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("exponent=%d got=%x want=%x", exponent, math.Float64bits(got), math.Float64bits(want))
		}
	}
}
