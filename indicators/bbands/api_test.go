// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test exercises the public convenience facades without accessing internals.
// Each facade must preserve the canonical result, error precedence and ownership.
package bbands_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/indicators/bbands"
)

// TestComputeFacades_BitParity checks all three convenience policies against the canonical
// facade on distinct arithmetic regimes, including empty and entirely masked histories.
func TestComputeFacades_BitParity(t *testing.T) {
	// Exercise compact, wide, signed, constant and large-origin data without changing policy.
	for _, tc := range []struct {
		name string
		x    []float64
	}{
		{"nil", nil}, {"empty", []float64{}}, {"warmup", []float64{2}},
		{"compact", quotes(64)}, {"wide", []float64{1e-200, 2, 1e-200, 2, 3, 1}},
		{"signed", []float64{-4, -2, 0, 2, 4, 0, -2, -4}},
		{"constant", []float64{3, 3, 3, 3, 3}},
		{"large-offset", []float64{1e16, 1e16, 1e16 + 2, 1e16 + 4}},
		{"subnormal", []float64{0, math.SmallestNonzeroFloat64, 0, math.SmallestNonzeroFloat64}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, f := range facades(3, 0.125) {
				t.Run(f.name, func(t *testing.T) {
					// The expected result is computed through the original public API, not private helpers.
					assertFacadeParity(t, f, tc.x)
				})
			}
		})
	}
	// A full classic window must begin exactly at index 19, with no padding or fallback.
	r, err := bbands.ComputeClassic(context.Background(), quotes(20))
	mustErrorIs(t, err, nil)
	mustEqualBool(t, r.Valid[18], false, "classic final warmup")
	mustEqualBool(t, r.Valid[19], true, "classic first complete window")
	// P=1 is population-only; the sample facade must retain the denominator error.
	for _, f := range facades(1, 2) {
		assertFacadeParity(t, f, []float64{2, -3, 0})
	}
}

// TestComputeFacades_ErrorPrecedence proves wrappers neither validate in a different order
// nor swallow errors from defined channels that cannot be represented.
func TestComputeFacades_ErrorPrecedence(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel() // Deterministically cancel before any options or history are inspected.
	expired, stop := context.WithDeadline(ctx, time.Unix(1, 0))
	defer stop()
	badHistory := []float64{math.NaN(), math.Inf(1)}
	for _, f := range facades(0, math.NaN()) {
		t.Run(f.name, func(t *testing.T) {
			for _, tc := range []struct {
				name string
				ctx  context.Context
				want error
			}{
				{"nil-context", nil, bbands.ErrNilContext},
				{"canceled", canceled, context.Canceled},
				{"deadline", expired, context.DeadlineExceeded},
			} {
				t.Run(tc.name, func(t *testing.T) {
					r, err := f.call(tc.ctx, badHistory)
					mustNilState(t, r, true, "wrapper atomic error")
					mustErrorIs(t, err, tc.want)
				})
			}
			// Classic has fixed valid options, whereas the other wrappers preserve invalid caller policy.
			assertFacadeParity(t, f, badHistory)
			assertFacadeParity(t, f, nil)
		})
	}
	// Explicit invalid options must remain invalid, even with no observations.
	for _, p := range []int{math.MinInt, -1, 0, 1, math.MaxInt} {
		for _, k := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1), math.SmallestNonzeroFloat64} {
			for _, f := range facades(p, k)[:2] {
				assertFacadeParity(t, f, nil)
			}
		}
	}
	// Every facade must reject invalid observations even during an all-warmup batch.
	for _, f := range facades(3, 2) {
		for _, invalid := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			r, err := f.call(ctx, []float64{invalid})
			mustNilState(t, r, true, "nonfinite warmup")
			mustErrorIs(t, err, bbands.ErrNonFinite)
		}
		// Compare a late shock after an initially constant positive history.
		x := make([]float64, 21)
		for i := range x {
			x[i] = math.MaxFloat64 / 2
		}
		x[len(x)-1] = math.MaxFloat64
		// For the classic window the chosen shock does not necessarily overflow; compare canonical
		// behavior for that history and separately exercise a guaranteed classic overflow below.
		assertFacadeParity(t, f, x)
		for i := range x {
			x[i] = math.MaxFloat64
		}
		x[len(x)-1] = -math.MaxFloat64
		r, err := f.call(ctx, x)
		mustNilState(t, r, true, "late overflowing window")
		mustErrorIs(t, err, bbands.ErrOverflow)
		// Validation of a later nonfinite cell takes precedence over an earlier overflow.
		x = append(x, math.NaN())
		r, err = f.call(ctx, x)
		mustNilState(t, r, true, "whole-history validation")
		mustErrorIs(t, err, bbands.ErrNonFinite)
	}
}

// TestComputeFacades_OwnershipAndFinalCancellation verifies that wrappers introduce neither
// shared result buffers nor a cancellation gap after the canonical facade's computation.
func TestComputeFacades_OwnershipAndFinalCancellation(t *testing.T) {
	x := quotes(24)
	for _, f := range facades(3, 2) {
		t.Run(f.name, func(t *testing.T) {
			ctx := context.Background()
			want := compute(t, x, f.opts)
			got, err := f.call(ctx, x)
			mustErrorIs(t, err, nil)
			assertShape(t, got, len(x))
			assertSame(t, got, want, len(x))
			// Mutate each returned slice at the same full-window index and check detachment.
			i := len(x) - 1
			for j, c := range channels(got) {
				c[i] = -12345
				for k, other := range channels(got) {
					if k > j {
						assertBits(t, other[i], channels(want)[k][i], "wrapper independent channels")
					}
				}
			}
			for j, m := range masks(got) {
				m[i] = !m[i]
				for k, other := range masks(got) {
					if k > j {
						mustEqualBool(t, other[i], masks(want)[k][i], "wrapper independent masks")
					}
				}
			}
			assertSame(t, want, compute(t, x, f.opts), len(x))
			// Measure actual poll count rather than coupling the test to a hardcoded call count.
			probe, release := pollContext(0)
			_, err = f.call(probe, x)
			release()
			mustErrorIs(t, err, nil)
			for _, at := range []int{1, probe.calls / 2, probe.calls} {
				c, stop := pollContext(at)
				r, err := f.call(c, x)
				stop()
				mustNilState(t, r, true, "wrapper cancellation")
				mustErrorIs(t, err, context.Canceled)
			}
		})
	}
}
