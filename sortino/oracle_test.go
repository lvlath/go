// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test exercises independent rational oracle and metamorphic checks.
// Oracle arithmetic lives in test_helper_test.go and never uses a production helper.
package sortino_test

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// TestSortino_RationalOracle checks ordinary fractions and the entire finite exponent domain.
// A fixed seed and independent rational moments make failures reproducible.
func TestSortino_RationalOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(38010))
	for trial := 0; trial < 250; trial++ {
		n := rng.Intn(17)
		r, target := make([]float64, n), make([]float64, n)
		for i := range r {
			if trial%2 == 0 {
				r[i] = float64(rng.Intn(2001)-1000) / 8192
				target[i] = float64(rng.Intn(31)-15) / 8192
			} else {
				// Preserve the entire finite exponent range.
				r[i] = finiteFromBits(rng.Uint64())
				target[i] = finiteFromBits(rng.Uint64())
				// Mix full exponent range, including values near MaxFloat64.
				if i%3 == 0 {
					r[i] = math.Ldexp(float64(rng.Intn(3)-1), rng.Intn(2098)-1074)
				}
			}
		}
		k := []float64{0, 0.25, 12, 252, math.SmallestNonzeroFloat64, math.MaxFloat64}[trial%6]
		checkOracle(t, r, target, k)
	}
}

// TestSortino_MetamorphicExactPairTransforms checks invariance under exact paired transforms.
// All selected scale and shift operations are exact for these dyadic inputs.
func TestSortino_MetamorphicExactPairTransforms(t *testing.T) {
	r, target := fixture(37)
	want := *evaluate(t, r, target, 12)
	checkOracle(t, r, target, 12)
	slices.Reverse(r)
	slices.Reverse(target)
	mustResult(t, evaluate(t, r, target, 12), want)
	for i := range r {
		r[i] *= 8
		target[i] *= 8
	}
	mustResult(t, evaluate(t, r, target, 12), want)
	for i := range r {
		r[i] += 4
		target[i] += 4
	}
	mustResult(t, evaluate(t, r, target, 12), want)
	checkOracle(t, r, target, 12)
	checkOracle(t, []float64{-3, -2, -1}, []float64{0, 0, 0}, 0)
}
