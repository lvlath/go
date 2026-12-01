// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test compares event detection with independent exact rational arithmetic.
// Thresholds derived from rounded candidate widths are test inputs, never oracle decisions.
package fvg_test

import (
	"math"
	"math/rand"
	"testing"
)

// TestFVG_RationalOracle exercises nondegenerate candles across the binary64 exponent range.
// For each disjoint first/third pair, it also probes the threshold and its adjacent floats.
func TestFVG_RationalOracle(t *testing.T) {
	const (
		seed      = 42
		histories = 2000
	)
	r := rand.New(rand.NewSource(seed))
	for k := 0; k < histories; k++ {
		// Build finite, geometrically valid high/low pairs from independent bit patterns.
		n := 3 + r.Intn(15)
		h, l := randomRanges(r, n)
		w := math.Abs(finiteBits(r.Uint64()))
		assertOracle(t, h, l, w)

		// Probe the actual candidate geometry, not the outer range of two candles.
		for i := 2; i < n; i++ {
			switch {
			case l[i] > h[i-2]:
				for _, threshold := range neighboringThresholds(h[i-2], l[i]) {
					assertOracle(t, h, l, threshold)
				}
			case h[i] < l[i-2]:
				for _, threshold := range neighboringThresholds(h[i], l[i-2]) {
					assertOracle(t, h, l, threshold)
				}
			}
		}
	}
}

// FuzzDetect probes ordered and reversed point ranges at arbitrary finite bit patterns.
// The test includes the ambiguous rounded-width equality and its neighbors in every run.
func FuzzDetect(f *testing.F) {
	f.Add(uint64(0), math.Float64bits(1), math.Float64bits(1))
	f.Add(math.Float64bits(math.Ldexp(1, -54)), math.Float64bits(1), math.Float64bits(1))
	f.Add(math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), math.Float64bits(math.MaxFloat64))
	f.Add(math.Float64bits(math.Copysign(0, -1)), math.Float64bits(math.SmallestNonzeroFloat64), uint64(1))
	f.Fuzz(func(t *testing.T, a, b, w uint64) {
		p := []float64{finiteBits(a), 0, finiteBits(b)}
		assertOracle(t, p, p, math.Abs(finiteBits(w)))
		for _, threshold := range neighboringThresholds(min(p[0], p[2]), max(p[0], p[2])) {
			assertOracle(t, p, p, threshold)
		}
	})
}

// FuzzDetectRanges extends fuzzing to nonzero-range bars and middle-bar geometry.
// Normalizing each pair constructs a legal candle without changing original binary64 endpoint values.
func FuzzDetectRanges(f *testing.F) {
	f.Add(math.Float64bits(10), math.Float64bits(8), math.Float64bits(13), math.Float64bits(9), math.Float64bits(14), math.Float64bits(12), math.Float64bits(2))
	f.Add(math.Float64bits(13), math.Float64bits(11), math.Float64bits(11), math.Float64bits(8), math.Float64bits(9), math.Float64bits(7), math.Float64bits(2))
	f.Fuzz(func(t *testing.T, a, b, c, d, e, g, w uint64) {
		h, l := rangesFromBits(a, b, c, d, e, g)
		assertOracle(t, h, l, math.Abs(finiteBits(w)))
		if l[2] > h[0] {
			for _, threshold := range neighboringThresholds(h[0], l[2]) {
				assertOracle(t, h, l, threshold)
			}
		} else if h[2] < l[0] {
			for _, threshold := range neighboringThresholds(h[2], l[0]) {
				assertOracle(t, h, l, threshold)
			}
		}
	})
}
