// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public chronological detector contract.
// Fixtures and checks are self-contained; no internal test exports or reflection are used.

package cusum_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/timeseries/cusum"
)

// TestCUSUM_RationalOracle compares fixed vectors and deterministic broad-exponent trajectories with exact rational arithmetic.
func TestCUSUM_RationalOracle(t *testing.T) {
	m, tiny := math.MaxFloat64, math.SmallestNonzeroFloat64
	cases := []struct {
		o       cusum.Options
		p, n, x float64
	}{
		{cusum.Options{Center: -m, Scale: m, Threshold: m}, 0, 0, m},
		{cusum.Options{Center: m, Scale: m, Threshold: m}, 0, 0, -m},
		{cusum.Options{Center: tiny, Scale: m, Threshold: 1}, 0, 0, 2 * tiny},
		{cusum.Options{Center: 1, Scale: 3, Threshold: m}, 0, 0, math.Ldexp(1, -54)},
		{cusum.Options{Scale: 1, Allowance: m, Threshold: m}, m / 2, 0, m},
		{cusum.Options{Scale: 1, Allowance: m, Threshold: m}, 0, m / 2, -m},
		{cusum.Options{Scale: 1, Allowance: m, Threshold: m}, 0, 0, -m},
		{cusum.Options{Scale: 1, Allowance: math.Ldexp(1, -54), Threshold: m}, 1, 0, math.Ldexp(1, -53)},
		{cusum.Options{Scale: 1, Allowance: math.Ldexp(1, -54), Threshold: m}, 0, 1, -math.Ldexp(1, -53)},
		{cusum.Options{Scale: 1, Allowance: math.Ldexp(1, -53), Threshold: m}, math.Nextafter(1, 2), 0, math.Ldexp(1, -52)},
		{cusum.Options{Center: math.Ldexp(1, -54), Scale: 2, Threshold: 1}, 0, 0, 1},
		{cusum.Options{Center: -tiny, Scale: 2, Threshold: 1}, 0, 0, 0},
		{cusum.Options{Center: -m, Scale: tiny, Threshold: 1}, 0, 0, m},
		{cusum.Options{Center: -tiny, Scale: m, Threshold: 1}, 0, 0, m},
		{cusum.Options{Scale: 1, Allowance: tiny, Threshold: m}, m / 2, 0, -m},
	}
	for _, c := range cases {
		s := newStream(t, c.o)
		st := s.Snapshot()
		st.Next, st.Positive, st.Negative = 5, c.p, c.n
		if err := s.Restore(st); err != nil {
			t.Fatal(err)
		}
		compareOracle(t, s, c.x, true)
	}
	rng := rand.New(rand.NewSource(44016))
	for i := 0; i < 6000; i++ {
		o := cusum.Options{Center: randomFinite(rng), Scale: positive(rng), Allowance: math.Abs(randomFinite(rng)), Threshold: positive(rng)}
		if i%3 == 0 {
			o.Center = 0
		}
		if i%5 == 0 {
			o.Scale = 1
		}
		if i%7 == 0 {
			o.Allowance = 0
		}
		if i%11 == 0 {
			o.Threshold = m
		}
		s := newStream(t, o)
		st := s.Snapshot()
		st.Next = 1
		st.Positive = math.Min(math.Abs(randomFinite(rng)), math.Nextafter(o.Threshold, 0))
		st.Negative = math.Min(math.Abs(randomFinite(rng)), math.Nextafter(o.Threshold, 0))
		if err := s.Restore(st); err != nil {
			t.Fatal(err)
		}
		for j := 0; j < 3; j++ {
			compareOracle(t, s, randomFinite(rng), j != 2 || i%9 != 0)
		}
	}
	x, mask := marketFixture(1000)
	s := newStream(t, cusum.Options{Center: .03, Scale: .17, Allowance: .35, Threshold: 4})
	for i, v := range x {
		compareOracle(t, s, v, mask[i])
	}
}

// The suffix oracle independently checks the exact dyadic regime, in which all
// intermediate sums fit binary64. It deliberately does not apply to general rounding.
func TestCUSUM_DyadicSuffixOracle(t *testing.T) {
	x, mask := marketFixture(400)
	o := goldenOptions()
	want := []cusum.Event{}
	start := 0
	for i := range x {
		if !mask[i] {
			start = i + 1
			continue
		}
		var p, n, sp, sn float64
		for j := i; j >= start; j-- {
			sp += x[j] - o.Allowance
			sn += -x[j] - o.Allowance
			p = max(p, sp)
			n = max(n, sn)
		}
		if p >= o.Threshold {
			want = append(want, cusum.Event{Index: int64(i), Side: cusum.Up, Score: p})
			start = i + 1
		} else if n >= o.Threshold {
			want = append(want, cusum.Event{Index: int64(i), Side: cusum.Down, Score: n})
			start = i + 1
		}
	}
	assertEvents(t, mustDetect(t, x, mask, o), want)
}

// TestCUSUM_WideCarry exercises limb boundaries, exponent extremes, and nontrivial normalization.
func TestCUSUM_WideCarry(t *testing.T) {
	// Equal exponents at the top of a limb force carry into the third word.
	// Non-power-of-two scale forces exact division even when the sum overflows.
	for exponent := 13; exponent <= 1023; exponent += 64 {
		x := math.Ldexp(math.Nextafter(2, 1), exponent)
		c := math.Nextafter(x, 0)
		s := newStream(t, cusum.Options{Center: -c, Scale: 3, Threshold: math.MaxFloat64})
		compareOracle(t, s, x, true)
	}
	// Maximal significands straddling the 128-bit boundary of the integer grid.
	for exponent := -1000; exponent <= 1023; exponent++ {
		x := math.Ldexp(math.Nextafter(2, 1), exponent)
		s := newStream(t, cusum.Options{Center: -x, Scale: math.MaxFloat64, Threshold: 1})
		compareOracle(t, s, x, true)
	}
}

// TestCUSUM_CarryCancellation checks wide ternary candidates with tiny allowances and potentially overflowing pairs.
func TestCUSUM_CarryCancellation(t *testing.T) {
	for exponent := -1000; exponent <= 1023; exponent++ {
		x := math.Ldexp(math.Nextafter(2, 1), exponent)
		// Sum of these same-sign terms has a carry at limb boundaries. Tiny allowance
		// makes both candidate intermediate additions inexact in selected cases.
		s := newStream(t, cusum.Options{Scale: 1, Allowance: math.SmallestNonzeroFloat64, Threshold: math.MaxFloat64})
		st := s.Snapshot()
		st.Next = 1
		st.Positive = math.Min(x, math.Nextafter(math.MaxFloat64, 0))
		if err := s.Restore(st); err != nil {
			t.Fatal(err)
		}
		compareOracle(t, s, math.Nextafter(x, 0), true)
	}
}

// TestCUSUM_ExponentGridRegression exercises the normal exponent decoding across
// all normal binary64 exponent fields and the normal/subnormal transition.
// An inexact opposite-sign sum forces the wide normalization path when possible.
func TestCUSUM_ExponentGridRegression(t *testing.T) {
	for exponent := -1022; exponent <= 1023; exponent++ {
		x := math.Ldexp(math.Nextafter(2, 1), exponent)
		// The unequal significands produce an odd low bit in the exact numerator.
		center := -math.Nextafter(x, 0)
		for _, sign := range []float64{1, -1} {
			s := newStream(t, cusum.Options{Center: sign * center, Scale: x, Threshold: 4})
			compareOracle(t, s, sign*x, true)
		}
	}
	minNormal := math.Ldexp(1, -1022)
	for _, scale := range []float64{math.SmallestNonzeroFloat64, math.Nextafter(minNormal, 0), minNormal, math.Nextafter(minNormal, 1)} {
		s := newStream(t, cusum.Options{Center: -math.SmallestNonzeroFloat64, Scale: scale, Threshold: math.MaxFloat64})
		compareOracle(t, s, 1, true)
	}
}

// TestCUSUM_CarryAcrossAdjacentOperands forces a carry beyond the two limbs
// written by the second operand. The first operand fills the top 53 bits of
// the following limb; the smaller second operand straddles the lower boundary.
func TestCUSUM_CarryAcrossAdjacentOperands(t *testing.T) {
	for exponent := 13; exponent <= 1023; exponent += 64 {
		x := math.Ldexp(math.Nextafter(2, 1), exponent)
		c := math.Ldexp(math.Nextafter(2, 1), exponent-12)
		for _, sign := range []float64{1, -1} {
			s := newStream(t, cusum.Options{Center: -sign * c, Scale: x, Threshold: 4})
			compareOracle(t, s, sign*x, true)
		}
	}
}

// TestCUSUM_RoundingBoundaryVectors pins exact half-way underflow, rounded
// representability at the upper boundary, and complete-expression rounding.
func TestCUSUM_RoundingBoundaryVectors(t *testing.T) {
	tiny, maxFinite := math.SmallestNonzeroFloat64, math.MaxFloat64
	for _, sign := range []float64{1, -1} {
		for _, numerator := range []float64{tiny, 3 * tiny, 5 * tiny, 7 * tiny} {
			s := newStream(t, cusum.Options{Scale: 2, Threshold: maxFinite})
			compareOracle(t, s, sign*numerator, true)
		}
		for _, addend := range []float64{math.Ldexp(1, 969), math.Ldexp(1, 970), math.Ldexp(1, 971)} {
			// M + 2^969 rounds back to M; M + 2^970 is the overflow halfway boundary.
			s := newStream(t, cusum.Options{Center: -sign * addend, Scale: 1, Threshold: maxFinite})
			compareOracle(t, s, sign*maxFinite, true)
		}
	}
	// A represented previous score plus an inexact pair may still cancel exactly into range.
	s := newStream(t, cusum.Options{Scale: 1, Allowance: maxFinite, Threshold: maxFinite})
	st := s.Snapshot()
	st.Next, st.Positive = 9, maxFinite/2
	mustErrorIs(t, s.Restore(st), nil)
	compareOracle(t, s, maxFinite, true)
}

// TestCUSUM_NormalizationDoubleRoundingRegression pins a one-ULP false alarm
// that occurs if x-Center is rounded before division by a nonidentity scale.
func TestCUSUM_NormalizationDoubleRoundingRegression(t *testing.T) {
	const center = 0x1p-56
	const scale = 1.1
	const exactRounded = 0x1.d1745d1745d16p-1
	const naiveRounded = 0x1.d1745d1745d17p-1
	for _, sign := range []float64{1, -1} {
		// The naive numerator rounds to one, producing the next larger quotient.
		o := cusum.Options{Center: sign * center, Scale: scale, Threshold: naiveRounded}
		s := newStream(t, o)
		event, ok, err := s.Push(sign, true)
		mustErrorIs(t, err, nil)
		if ok || event != (cusum.Event{}) {
			t.Fatal("double-rounded quotient falsely crossed", event)
		}
		st := s.Snapshot()
		want := newStream(t, o).Snapshot()
		want.Next = 1
		if sign > 0 {
			want.Positive = exactRounded
		} else {
			want.Negative = exactRounded
		}
		assertState(t, st, want)
	}
}

// TestCUSUM_RecurrenceDoubleRoundingRegression pins a midpoint that would cross
// the threshold if the ternary expression were split into two rounded operations.
func TestCUSUM_RecurrenceDoubleRoundingRegression(t *testing.T) {
	previous := math.Nextafter(1, 2) // Odd retained significand, one ULP above 1.
	h := math.Nextafter(previous, 2) // The next even significand is the false-alarm boundary.
	for _, sign := range []float64{1, -1} {
		s := newStream(t, cusum.Options{Scale: 1, Allowance: 0x1p-54, Threshold: h})
		st := s.Snapshot()
		st.Next = 1
		if sign > 0 {
			st.Positive = previous
		} else {
			st.Negative = previous
		}
		mustErrorIs(t, s.Restore(st), nil)
		compareOracle(t, s, sign*0x1p-53, true)
		st.Next++
		assertState(t, s.Snapshot(), st) // Correct complete-expression rounding leaves the score unchanged.
	}
}

// FuzzCUSUM_RationalStep varies raw binary64 encodings across normalization,
// recurrence, saved-state domains, gaps, and valid non-finite observation errors.
// Every admitted step is checked against the independent rational oracle.
func FuzzCUSUM_RationalStep(f *testing.F) {
	f.Add(uint64(0), math.Float64bits(1), uint64(0), math.Float64bits(3), uint64(0), uint64(0), math.Float64bits(3), true)
	f.Add(math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), uint64(0), math.Float64bits(2), uint64(0), uint64(0), math.Float64bits(math.MaxFloat64), true)
	f.Add(uint64(0), math.Float64bits(1), uint64(0), math.Float64bits(3), math.Float64bits(1), math.Float64bits(2), math.Float64bits(math.NaN()), false)
	f.Fuzz(func(t *testing.T, centerBits, scaleBits, kBits, hBits, pBits, nBits, xBits uint64, valid bool) {
		scale := math.Abs(finiteFromBits(scaleBits))
		if scale == 0 {
			scale = math.SmallestNonzeroFloat64
		}
		h := math.Abs(finiteFromBits(hBits))
		if h == 0 {
			h = math.SmallestNonzeroFloat64
		}
		o := cusum.Options{Center: finiteFromBits(centerBits), Scale: scale, Allowance: math.Abs(finiteFromBits(kBits)), Threshold: h}
		s := newStream(t, o)
		st := s.Snapshot()
		st.Next = 1
		st.Positive = math.Min(math.Abs(finiteFromBits(pBits)), math.Nextafter(h, 0))
		st.Negative = math.Min(math.Abs(finiteFromBits(nBits)), math.Nextafter(h, 0))
		mustErrorIs(t, s.Restore(st), nil)
		compareOracle(t, s, math.Float64frombits(xBits), valid)
	})
}
