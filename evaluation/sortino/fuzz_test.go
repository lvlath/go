// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test exercises public boundary admission and exact-result parity.
// Invalid encodings, unequal lengths and contexts use sentinel assertions; finite
// admitted inputs use an independent oracle, and wrappers preserve the complete result.
package sortino_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/sortino"
)

// FuzzCompute explores raw binary64 encodings and explicit context/shape modes.
// Each seed and generated case also tests both wrappers and read-only input ownership.
func FuzzCompute(f *testing.F) {
	// Anchor mixed excess, wide cancellation, invalid data, and independent underflow recovery.
	f.Add(math.Float64bits(-1), math.Float64bits(2), uint64(0), uint64(0), math.Float64bits(8), uint8(0))
	f.Add(math.Float64bits(math.MaxFloat64), math.Float64bits(-math.MaxFloat64), math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), uint64(0), uint8(0))
	f.Add(math.Float64bits(math.NaN()), uint64(0), uint64(0), uint64(0), uint64(0), uint8(0))
	f.Add(math.Float64bits(-math.SmallestNonzeroFloat64), math.Float64bits(math.MaxFloat64), uint64(0), uint64(0), uint64(0), uint8(0))
	f.Add(math.Float64bits(-1), math.Float64bits(1), uint64(0), uint64(0), math.Float64bits(math.SmallestNonzeroFloat64), uint8(0))
	f.Add(math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), uint64(0), math.Float64bits(-math.Ldexp(1, -500)), math.Float64bits(math.MaxFloat64), uint8(0))
	f.Fuzz(func(t *testing.T, r0, r1, t0, t1, kbits uint64, mode uint8) {
		r := []float64{math.Float64frombits(r0), math.Float64frombits(r1)}
		target := []float64{math.Float64frombits(t0), math.Float64frombits(t1)}
		k := math.Float64frombits(kbits)
		var ctx = context.Background()
		// Change structure without normalizing away the original bit patterns.
		switch mode % 8 {
		case 1:
			r = nil
		case 2:
			r = r[:1]
		case 3:
			ctx = nil
		case 4:
			r, target = nil, nil
		case 5:
			target = nil
		case 6:
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			ctx = canceled
		case 7:
			target = target[:1]
		}
		rBefore, tBefore := slices.Clone(r), slices.Clone(target)
		// Predict the admission outcome independently, using the documented precedence.
		var want error
		switch {
		case ctx == nil:
			want = sortino.ErrNilContext
		case ctx.Err() != nil:
			want = ctx.Err()
		case k < 0 || math.IsNaN(k) || math.IsInf(k, 0):
			want = sortino.ErrInvalidOption
		case len(r) != len(target):
			want = sortino.ErrShape
		default:
			for i := range r {
				if math.IsNaN(r[i]) || math.IsInf(r[i], 0) || math.IsNaN(target[i]) || math.IsInf(target[i], 0) {
					want = sortino.ErrNonFinite
					break
				}
			}
		}
		canonical, canonicalErr := sortino.Compute(ctx, r, target, sortino.Options{PeriodsPerYear: k})
		if want == nil {
			// The exact oracle handles successful statuses and genuine output overflow.
			checkOracle(t, r, target, k)
		} else {
			mustErrorIs(t, canonicalErr, want)
			mustNilState(t, canonical, true, "fuzz error atomicity")
			if errors.Is(want, sortino.ErrShape) {
				// A missing nil counterpart adds an identity; an allocated short slice does not.
				if r == nil || target == nil {
					mustErrorIs(t, canonicalErr, sortino.ErrNilInput)
				}
			}
		}
		// Annualization wrapper must preserve the result even for invalid K or context.
		got, err := sortino.ComputeWithAnnualization(ctx, r, target, k)
		mustFacadeOutcome(t, got, err, canonical, canonicalErr)
		// Default deliberately omits K, including invalid values supplied to the other API.
		canonical, canonicalErr = sortino.Compute(ctx, r, target, sortino.Options{})
		got, err = sortino.ComputeDefault(ctx, r, target)
		mustFacadeOutcome(t, got, err, canonical, canonicalErr)
		mustInputBits(t, r, rBefore, "fuzz returns")
		mustInputBits(t, target, tBefore, "fuzz target")
	})
}
