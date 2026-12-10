// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test validates exact numerical behavior against independent references.
// AI-Hints: oracle uses direct rational mean and residuals, not production
// lattice numerators, root enclosures, or radical comparisons.
package bbands_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/indicators/bbands"
)

// TestBBands_RationalOracle compares every complete window across signed and extreme regimes.
// The fixed-seed heterogeneous fixtures extend the hand-derived acceptance vectors.
func TestBBands_RationalOracle(t *testing.T) {
	s, maxN := math.SmallestNonzeroFloat64, math.MaxFloat64
	cases := []struct {
		x       []float64
		p, ddof int
		k       float64
	}{
		{quotes(48), 14, 0, 2}, {quotes(36), 7, 1, 1.25},
		{[]float64{1e16, 1e16, 1e16 + 2, 1e16 + 4, 1e16, 1e16 - 2}, 3, 0, 0.1},
		{[]float64{0, s, 0, -s, 0, s}, 2, 0, 1},
		{[]float64{-maxN / 2, maxN}, 2, 0, 1},
		{[]float64{-maxN, maxN}, 2, 0, 0.75},
		{[]float64{1e-300, 2e-300, 3e-300, 1e-300}, 3, 1, 0.25},
		{[]float64{1e300, 2e300, 3e300, 1e300}, 3, 1, 0.25},
		{[]float64{0, -1, 1, s}, 3, 0, 1},
		{[]float64{2, math.Nextafter(2, 3), 0, s}, 4, 0, 0.25},
		{[]float64{-2, -math.Nextafter(2, 3), 0, -s}, 4, 0, 0.25},
		{[]float64{2, math.Nextafter(2, 3), 0, -s}, 4, 0, 0.25},
		{[]float64{1, 2, 3}, 3, 1, 2},
		{[]float64{1, 2}, 2, 0, s},
		{[]float64{math.Nextafter(maxN, 0), maxN}, 2, 0, math.Nextafter(1, 2)},
		{quotes(515), 513, 1, 2},
	}
	for _, tc := range cases {
		assertOracle(t, tc.x, bbands.Options{Period: tc.p, DDOF: tc.ddof, Multiplier: tc.k})
	}
	// Deterministic heterogeneous magnitudes and signed windows.
	rng := rand.New(rand.NewSource(612))
	for i := 0; i < 60; i++ {
		x := make([]float64, 3+rng.Intn(8))
		for j := range x {
			x[j] = math.Ldexp(float64(rng.Intn(201)-100)/64, rng.Intn(1201)-600)
		}
		p := 2 + rng.Intn(len(x)-1)
		assertOracle(t, x, bbands.Options{Period: p, DDOF: i % 2, Multiplier: 0.25 + float64(i%7)/4})
	}
}

// FuzzCompute exercises finite and nonfinite IEEE bit patterns, invalid options,
// shape, atomicity, masks and the independent oracle for small valid windows.
func FuzzCompute(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0, 0, 0, 240, 63, 0, 0, 0, 0, 0, 0, 0, 64}, uint8(2), int8(0), math.Float64bits(1))
	f.Add([]byte{1, 0, 0, 0, 0, 0, 0, 0}, uint8(1), int8(0), math.Float64bits(2))
	f.Add([]byte{0, 0, 0, 0, 0, 0, 240, 127}, uint8(1), int8(0), math.Float64bits(2))
	f.Fuzz(func(t *testing.T, data []byte, p uint8, ddof int8, k uint64) {
		data = data[:min(len(data), 64)]
		x := make([]float64, len(data)/8)
		finite := true
		for i := range x {
			x[i] = math.Float64frombits(binary.LittleEndian.Uint64(data[8*i : 8*i+8]))
			finite = finite && !math.IsNaN(x[i]) && !math.IsInf(x[i], 0)
		}
		o := bbands.Options{Period: int(p) % 12, DDOF: int(ddof) % 3, Multiplier: math.Float64frombits(k)}
		valid := o.Period >= 1 && o.Period > o.DDOF && (o.DDOF == 0 || o.DDOF == 1) && o.Multiplier > 0 && !math.IsInf(o.Multiplier, 0)
		if valid && finite {
			assertOracle(t, x, o)
			return
		}
		r, err := bbands.Compute(context.Background(), x, o)
		mustNilState(t, r, true, "fuzz atomic")
		if !valid {
			mustErrorIs(t, err, bbands.ErrInvalidOption)
		} else if !errors.Is(err, bbands.ErrNonFinite) {
			t.Fatalf("nonfinite: %v", err)
		}
	})
}

// TestBBands_ExactRationalCancellation checks non-dyadic rational centers and deviations.
// In particular, a rational sigma of 2/5 multiplied by 1/2 cancels mean=1/5 exactly.
func TestBBands_ExactRationalCancellation(t *testing.T) {
	for _, sign := range []float64{1, -1} {
		// Four zero observations and one signed unit give population variance 4/25.
		x := []float64{0, 0, sign, 0, 0}
		o := bbands.Options{Period: 5, DDOF: 0, Multiplier: 0.5}
		assertOracle(t, x, o)
		r := compute(t, x, o)
		i := len(x) - 1
		if sign > 0 {
			assertBits(t, r.Lower[i], 0, "exact rational lower cancellation")
			assertBits(t, r.PercentB[i], 0, "defined exact zero PercentB")
			assertBits(t, r.Bandwidth[i], 2, "positive rational center")
		} else {
			assertBits(t, r.Upper[i], 0, "exact rational upper cancellation")
			assertBits(t, r.PercentB[i], 1, "defined exact one PercentB")
		}
		mustEqualBool(t, r.PercentBValid[i], true, "rational width defined")
		mustEqualBool(t, r.BandwidthValid[i], sign > 0, "exact center sign")
		// Adjacent represented multipliers put the formerly zero band on opposite sides of zero.
		for _, k := range []float64{math.Nextafter(0.5, 0), math.Nextafter(0.5, 1)} {
			o.Multiplier = k
			assertOracle(t, x, o)
		}
	}
}

// TestBBands_NearestEvenMidpoints protects both tie parities, signed zero and subnormal
// boundaries without relying on a large price-relative tolerance.
func TestBBands_NearestEvenMidpoints(t *testing.T) {
	// A mean halfway between adjacent values must select the even encoding on either side.
	first := 1.0
	second := math.Nextafter(first, 2)
	third := math.Nextafter(second, 2)
	for _, tc := range []struct {
		x      []float64
		middle float64
	}{
		{[]float64{first, second}, first},
		{[]float64{second, third}, third},
		{[]float64{-first, -second}, -first},
		{[]float64{-second, -third}, -third},
		{[]float64{0, math.SmallestNonzeroFloat64}, 0},
		{[]float64{-math.SmallestNonzeroFloat64, 0}, math.Copysign(0, -1)},
		{[]float64{math.SmallestNonzeroFloat64, 2 * math.SmallestNonzeroFloat64}, 2 * math.SmallestNonzeroFloat64},
	} {
		o := bbands.Options{Period: 2, DDOF: 0, Multiplier: 0.5}
		assertOracle(t, tc.x, o)
		r := compute(t, tc.x, o)
		assertBits(t, r.Middle[1], tc.middle, "nearest-even mean")
	}
}

// TestBBands_RepresentationTransitions reuses one invocation's scratch across wide and compact
// grids, exact constants, signed centers and a later nonconstant window.
func TestBBands_RepresentationTransitions(t *testing.T) {
	// The tiny observation forces a wide representation next to ordinary prices; its eviction
	// allows compact arithmetic again. Constant windows must not retain a previous H^2 cache.
	x := []float64{100, 101, 100, 1e-200, 99, 100, 101, 100, 100, 100, 100, -1, 0, 1, 2, 3, 3, 3, 4}
	for _, ddof := range []int{0, 1} {
		assertOracle(t, x, bbands.Options{Period: 3, DDOF: ddof, Multiplier: 0.75})
		// Exercise windows just below, at and above the compact size boundary.
		for _, period := range []int{511, 512, 513} {
			assertOracle(t, quotes(period+2), bbands.Options{Period: period, DDOF: ddof, Multiplier: 1.25})
		}
	}
}

// TestBBands_PowerOfTwoScaling checks the unit-change law for exactly representable inputs.
// Bands scale with the observations, while PercentB and Bandwidth remain bit-identical.
func TestBBands_PowerOfTwoScaling(t *testing.T) {
	x := []float64{8, 10, 12, 9, 15, 11, 8, 8, 8, 8, 14, 16}
	o := bbands.Options{Period: 4, DDOF: 1, Multiplier: 1.25}
	base := compute(t, x, o)
	for _, exponent := range []int{-900, -30, 30, 900} {
		scaled := make([]float64, len(x))
		for i, value := range x {
			scaled[i] = math.Ldexp(value, exponent)
		}
		r := compute(t, scaled, o)
		assertOracle(t, scaled, o)
		for i := range scaled {
			for j, mask := range masks(r) {
				mustEqualBool(t, mask[i], masks(base)[j][i], "scale-invariant mask")
			}
			for j, channel := range channels(r) {
				want := channels(base)[j][i]
				if j < 3 {
					want = math.Ldexp(want, exponent)
				}
				assertBits(t, channel[i], want, "power-of-two scaling")
			}
		}
	}
}

// TestBBands_PercentMidpointWideGrid forces a rounding ambiguity around one half.
// With P=2 and DDOF=0, |x_last-mean|=sigma exactly, so PercentB=1/2 +/- 1/(2k).
// The large exponent spread makes the intermediate integer enclosures nondegenerate,
// while the final ratio sits exactly at an IEEE midpoint. Correct rounding is independent
// of how many bits are needed to represent the original difference.
func TestBBands_PercentMidpointWideGrid(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	for _, tc := range []struct {
		x []float64
		k float64
	}{
		{[]float64{s, 1}, math.Ldexp(1, 53)}, // Halfway from 0.5 to its upper neighbor.
		{[]float64{1, s}, math.Ldexp(1, 54)}, // Halfway from 0.5 to its lower neighbor.
	} {
		o := bbands.Options{Period: 2, DDOF: 0, Multiplier: tc.k}
		assertOracle(t, tc.x, o)
		r := compute(t, tc.x, o)
		assertBits(t, r.PercentB[1], 0.5, "even PercentB midpoint")
		mustEqualBool(t, r.PercentBValid[1], true, "defined midpoint")
		// The next smaller multiplier increases the magnitude of the signed deviation,
		// moving the ratio just beyond the tie toward its adjacent representable value.
		o.Multiplier = math.Nextafter(tc.k, 0)
		assertOracle(t, tc.x, o)
		r = compute(t, tc.x, o)
		want := math.Nextafter(0.5, 1)
		if tc.x[1] < tc.x[0] {
			want = math.Nextafter(0.5, 0)
		}
		assertBits(t, r.PercentB[1], want, "adjacent PercentB beyond midpoint")
	}
}

// TestBBands_CompactResidualSigns verifies exact unsigned squaring through the public API.
// Reversible dyadic grids admit positive, negative and zero residuals within one window.
func TestBBands_CompactResidualSigns(t *testing.T) {
	// All magnitudes scale exactly on the first sample's grid; the final value is
	// the exact center in the first two cases and an extreme in the remaining cases.
	cases := [][]float64{
		{2.5, 3.5, 3},
		{-2.5, -3.5, -3},
		{3, 3, 2.5, 3.5},
		{-3, -3, -2.5, -3.5},
		{math.Nextafter(2, 0), -math.Nextafter(2, 0), 0},
		{-math.Nextafter(2, 0), 0, math.Nextafter(2, 0)},
	}
	for _, x := range cases {
		// Both estimators must preserve the exact squared residuals, regardless of sign.
		for _, ddof := range []int{0, 1} {
			assertOracle(t, x, bbands.Options{Period: len(x), DDOF: ddof, Multiplier: 0.5})
		}
	}
}
