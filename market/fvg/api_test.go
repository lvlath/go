// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test verifies all public facades against the canonical event contract.
// Directional projections must preserve validation, exact boundary bits and cancellation.
package fvg_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/market/fvg"
)

// TestFVG_FacadeEquivalence verifies policy shortcuts and stable directional projections.
// The fixtures include mixed, all-matching and empty output regimes and binary64 edge cases.
func TestFVG_FacadeEquivalence(t *testing.T) {
	for _, tc := range []struct {
		name      string
		high, low []float64
		width     float64
	}{
		{"mixed", []float64{10, 13, 14, 13, 12, 10, 9, 20, 23, 25, 1, 2, 3}, []float64{8, 9, 12, 11, 9, 8, 7, 19, 21, 24, 0, 1, 2}, 1},
		{"all-bullish", []float64{1, 2, 3, 4}, []float64{1, 2, 3, 4}, 0},
		{"all-bearish", []float64{4, 3, 2, 1}, []float64{4, 3, 2, 1}, 0},
		{"flat", []float64{3, 3, 3}, []float64{2, 2, 2}, 0},
		{"empty", []float64{}, []float64{}, 0},
		{"short", []float64{2, 3}, []float64{1, 2}, 0},
		{"signed-zero", []float64{math.Copysign(0, -1), 0, 1}, []float64{math.Copysign(0, -1), 0, 1}, math.Copysign(0, -1)},
		{"sub-ulp", []float64{math.Ldexp(1, -54), 0, 1}, []float64{math.Ldexp(1, -54), 0, 1}, 1},
		{"extreme", []float64{-math.MaxFloat64, 0, math.MaxFloat64}, []float64{-math.MaxFloat64, 0, math.MaxFloat64}, math.MaxFloat64},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			opts := fvg.Options{MinimumWidth: tc.width}
			want := oracle(tc.high, tc.low, tc.width)

			// Verify both scalar-policy shortcuts against independent exact arithmetic.
			got, err := fvg.DetectDefault(ctx, tc.high, tc.low)
			mustSucceed(t, err)
			equal(t, got, oracle(tc.high, tc.low, 0))
			got, err = fvg.DetectWithMinimumWidth(ctx, tc.high, tc.low, tc.width)
			mustSucceed(t, err)
			equal(t, got, want)

			// Confirm result provenance without reconstructing or normalizing any price.
			result, err := fvg.DetectResult(ctx, tc.high, tc.low, opts)
			mustSucceed(t, err)
			if result.IsNil() || result.BarCount != len(tc.high) || math.Float64bits(result.Options.MinimumWidth) != math.Float64bits(tc.width) {
				t.Fatalf("unexpected result metadata: %+v", result)
			}
			equal(t, result.Gaps, want)

			// Independently derive expected subsequences, including proper empty subsets.
			for _, projection := range directionalFacades() {
				subset := directionOracle(want, projection.direction)
				got, err := projection.detect(ctx, tc.high, tc.low, opts)
				mustSucceed(t, err)
				equal(t, got, subset)
				// A proper subset must not retain the discarded backing array.
				if len(subset) < len(want) && cap(got) != len(got) {
					t.Fatalf("direction %d retains capacity %d for %d events", projection.direction, cap(got), len(got))
				}
				if len(got) > 0 {
					got[0].Lower = 123456 // Independently owned output must not mutate another call.
				}
				equal(t, result.Gaps, want)
			}
		})
	}
}

// TestFVG_FacadeErrorPrecedence verifies that shortcuts cannot conceal invalid observations.
// Every option-aware facade must propagate the same sentinel and publish no artifact.
func TestFVG_FacadeErrorPrecedence(t *testing.T) {
	for _, tc := range invalidHistories(t) {
		t.Run(tc.name, func(t *testing.T) {
			opts := fvg.Options{MinimumWidth: tc.width}
			for _, projection := range directionalFacades() {
				got, err := projection.detect(tc.ctx, tc.high, tc.low, opts)
				mustErrorIs(t, err, tc.want)
				if got != nil {
					t.Fatalf("direction %d published %v on error", projection.direction, got)
				}
			}
			got, err := fvg.DetectWithMinimumWidth(tc.ctx, tc.high, tc.low, tc.width)
			mustErrorIs(t, err, tc.want)
			if got != nil {
				t.Fatal("scalar facade published events on error")
			}
			result, err := fvg.DetectResult(tc.ctx, tc.high, tc.low, opts)
			mustErrorIs(t, err, tc.want)
			if !result.IsNil() {
				t.Fatal("result facade published metadata on error")
			}
			// The default facade has no invalid-width input; every other error stays intact.
			if !errors.Is(tc.want, fvg.ErrInvalidOption) {
				got, err := fvg.DetectDefault(tc.ctx, tc.high, tc.low)
				mustErrorIs(t, err, tc.want)
				if got != nil {
					t.Fatal("default facade published events on error")
				}
			}
		})
	}
}

// TestFVG_FacadeCancellation verifies cancellation after canonical computation has succeeded.
// A direction projection may not leak its compacted prefix, and Result may not leak metadata.
func TestFVG_FacadeCancellation(t *testing.T) {
	const bars = 3075
	p := densePrices(bars)
	// Initial poll + four polls per validation pass + transition + four scan polls + final.
	const canonicalPolls = 15
	for _, poll := range []int{canonicalPolls + 1, canonicalPolls + 2, canonicalPolls + 4, canonicalPolls + 5} {
		for _, projection := range directionalFacades() {
			ctx, cancel := cancelAtPoll(poll)
			got, err := projection.detect(ctx, p, p, fvg.Options{})
			cancel()
			mustErrorIs(t, err, context.Canceled)
			if got != nil {
				t.Fatalf("direction %d published %d events at poll %d", projection.direction, len(got), poll)
			}
		}
	}
	ctx, cancel := cancelAtPoll(canonicalPolls + 1)
	result, err := fvg.DetectResult(ctx, p, p, fvg.Options{})
	cancel()
	mustErrorIs(t, err, context.Canceled)
	if !result.IsNil() {
		t.Fatal("canceled result must be nil")
	}

	// A zero-event directional projection still has a final publication poll.
	ctx, cancel = cancelAtPoll(4)
	got, err := fvg.DetectBullish(ctx, []float64{}, []float64{}, fvg.Options{})
	cancel()
	mustErrorIs(t, err, context.Canceled)
	if got != nil {
		t.Fatal("canceled empty projection must be nil")
	}
}
