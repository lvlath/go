// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test verifies composition against independent exact rational arithmetic.
// The reference helpers live in test_helper_test.go and never call a production kernel.
package keltner_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// TestKeltner_RationalOracle compares all rows across asymmetric periods and both seeds.
// A signed, gap-bearing 64-bar series exercises warmup, exact seeds and repeated updates.
func TestKeltner_RationalOracle(t *testing.T) {
	h, l, c := fixture(64)
	for i := range c {
		h[i] -= 100
		l[i] -= 100
		c[i] -= 100
	}
	for _, seed := range []ema.Seed{ema.SeedSMA, ema.SeedFirst} {
		for _, p := range []int{1, 2, 5, 17, 65} {
			for _, q := range []int{1, 2, 7, 19, 65} {
				o := options(p, q, seed)
				o.Multiplier = 1.37 // Non-dyadic decimal literal tests the represented multiplier.
				oracle(t, h, l, c, o)
			}
		}
	}
}

// TestKeltner_FusedBandBoundaries protects one-rounding semantics, overflow and tiny values.
// In particular, a product rounded to the center would erase a nonzero exact lower band.
func TestKeltner_FusedBandBoundaries(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	maxValue := math.MaxFloat64
	cases := []struct {
		name       string
		h, l, c, k float64
	}{
		{"cancellation-residue", 1, -math.Ldexp(1, -52), 1, math.Nextafter(1, 0)},
		{"product-rounds-to-center", 1, 0, 1, math.Nextafter(1, 2)},
		{"positive-underflow", tiny, 0, 0, 0.5},
		{"negative-underflow", 0, -tiny, 0, 0.5},
		{"fused-subnormal-sum", tiny, 0, tiny, 0.5},
		{"upper-overflow", maxValue, 0, maxValue, 2},
		{"lower-overflow", 0, -maxValue, -maxValue, 2},
		{"required-tr-overflow", maxValue, -maxValue, 0, tiny},
		{"rounds-to-max", maxValue, math.Nextafter(maxValue, 0), maxValue, 0.25},
		{"signed-zero", math.Copysign(0, -1), math.Copysign(0, -1), math.Copysign(0, -1), 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: tc.k, Seed: ema.SeedSMA}
			oracle(t, []float64{tc.h}, []float64{tc.l}, []float64{tc.c}, o)
		})
	}
	// Construct exactly representable operands k=1+2^-27, ATR=1-2^-27, Middle=1.
	// The exact width is 1-2^-54, whose separate rounding would produce 1.
	// Both candles have representable endpoints, so ATR is exactly the intended operand.
	k := 1 + math.Ldexp(1, -27)
	low := math.Ldexp(1, -27)
	o := keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: k, Seed: ema.SeedFirst}
	got := mustCompute(t, []float64{1}, []float64{low}, []float64{1}, o)
	checkRow(t, got, 0, true, 1, 2, math.Ldexp(1, -54))
	oracle(t, []float64{1}, []float64{low}, []float64{1}, o)
}

// TestKeltner_SequentialRoundingExtreme verifies that the oracle uses published
// dependency states on mixed-scale signed histories, not a whole-history exact mean.
func TestKeltner_SequentialRoundingExtreme(t *testing.T) {
	c := []float64{math.Ldexp(1, 900), math.Ldexp(1, -900), -math.Ldexp(1, 900), 0, math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 1, -1, 0}
	for _, seed := range []ema.Seed{ema.SeedFirst, ema.SeedSMA} {
		for _, p := range []int{1, 2, 3, math.MaxInt - 1} {
			o := keltner.Options{MeanPeriod: p, ATRPeriod: 2, Multiplier: 0.25, Seed: seed}
			oracle(t, c, c, c, o)
		}
	}
}
