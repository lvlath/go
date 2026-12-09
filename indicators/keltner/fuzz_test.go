// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test fuzzes public admission and two-observation arithmetic boundaries.
// This file rejects unexpected errors rather than accepting every failed calculation.
package keltner_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// FuzzCompute verifies sentinel precedence and exact rational parity across two candles.
//
// Implementation:
//   - Stage 1: Construct two aligned candles and an explicit policy from arbitrary inputs.
//   - Stage 2: Independently classify admission or evaluate the rational oracle.
//   - Stage 3: Require the exact category and nil result, or bitwise artifact equality.
//
// Behavior highlights:
//   - Two bars exercise price gaps, first-ready seeds and a rounded recurrence.
//   - Extreme signed prices, subnormals, invalid enums and periods are retained.
//
// AI-Hints: do not skip successful arithmetic comparison on extreme but finite inputs.
func FuzzCompute(f *testing.F) {
	f.Add(1.0, 0.0, 0.5, 2.0, 1.0, 1.5, 2.0, 2, 2, uint8(0))
	f.Add(math.MaxFloat64, -math.MaxFloat64, 0.0, 1.0, 0.0, 0.0, 1.0, 1, 1, uint8(1))
	f.Add(1.0, math.Ldexp(1, -27), 1.0, 1.0, 1.0, 1.0, 1+math.Ldexp(1, -27), 1, 1, uint8(1))
	f.Add(math.SmallestNonzeroFloat64, 0.0, 0.0, 0.0, -math.SmallestNonzeroFloat64, 0.0, 0.5, 1, 1, uint8(0))
	f.Add(0.0, 1.0, 0.0, math.NaN(), 0.0, 0.0, 2.0, 1, 1, uint8(0))
	f.Fuzz(func(t *testing.T, h0, l0, c0, h1, l1, c1, k float64, p, q int, seed uint8) {
		h, l, c := []float64{h0, h1}, []float64{l0, l1}, []float64{c0, c1}
		o := keltner.Options{MeanPeriod: p, ATRPeriod: q, Multiplier: k, Seed: ema.Seed(seed)}
		if want := admissionForFuzz(h, l, c, o); want != nil {
			r, err := keltner.Compute(context.Background(), h, l, c, o)
			mustError(t, r, err, want)
			return
		}
		oracle(t, h, l, c, o)
	})
}

// FuzzComputeValidHistory exercises a bounded, always-admitted multi-bar history.
// Unlike arbitrary boundary fuzzing, this target concentrates on seed completion,
// repeated recurrences, gaps and exact fused bands for both seed modes.
//
// Implementation:
//   - Stage 1: Decode at most 32 signed dyadic closes and asymmetric candle ranges.
//   - Stage 2: Select bounded explicit periods, seed and a positive dyadic multiplier.
//   - Stage 3: Compare every row against the independent rational oracle.
//
// Complexity: O(n) test work for n <= 32, independent of the original byte length.
// AI-Hints: keep all generated candles valid so numerical coverage is not dominated
// by early validation errors; preserve genuine gap and warmup behavior.
func FuzzComputeValidHistory(f *testing.F) {
	f.Add([]byte{0, 10, 200, 255, 128, 1, 32, 64, 90, 100, 21, 11}, uint8(3), uint8(5), uint8(4), false)
	f.Add([]byte{128, 128, 128, 128, 128, 128}, uint8(0), uint8(0), uint8(0), true)
	f.Add([]byte{}, uint8(7), uint8(7), uint8(255), false)
	f.Fuzz(func(t *testing.T, data []byte, p, q, scale uint8, first bool) {
		const maxBars = 32
		// Each complete triple is one observation. Ignore only a trailing incomplete
		// byte group in the test generator, never a candle in the production API.
		n := min(len(data)/3, maxBars)
		h, l, c := make([]float64, n), make([]float64, n), make([]float64, n)
		for i := range c {
			c[i] = float64(int(data[3*i])-128) / 4  // Signed exact quarter-unit close.
			h[i] = c[i] + float64(data[3*i+1]%16)/8 // Nonnegative upper excursion.
			l[i] = c[i] - float64(data[3*i+2]%16)/8 // Independent lower excursion.
		}
		seed := ema.SeedSMA
		if first {
			seed = ema.SeedFirst
		}
		o := keltner.Options{MeanPeriod: int(p%8) + 1, ATRPeriod: int(q%8) + 1, Multiplier: float64(int(scale)+1) / 16, Seed: seed}
		oracle(t, h, l, c, o)
	})
}
