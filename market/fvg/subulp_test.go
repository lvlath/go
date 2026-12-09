// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test anchors exact threshold decisions at binary64 boundaries.
// Rounded subtraction alone is deliberately insufficient for these fixtures.
package fvg_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/market/fvg"
)

// TestFVG_SubULPRoundingComparison checks both directions when subtraction rounds to one.
// Explicit expected events anchor the regression independently of the rational oracle.
func TestFVG_SubULPRoundingComparison(t *testing.T) {
	s := math.Ldexp(1, -54)
	for _, tc := range []struct {
		name         string
		lower, upper float64
		accept       bool
	}{
		{"round-up-positive", s, 1, false},
		{"round-down-positive", -s, 1, true},
		{"exact", 0, 1, true},
		{"round-up-negative", -1, -s, false},
		{"round-down-negative", -1, s, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Both orientation orders use the same exact interval geometry.
			for _, direction := range []fvg.Direction{fvg.Bullish, fvg.Bearish} {
				p := []float64{tc.lower, 0, tc.upper}
				if direction == fvg.Bearish {
					p[0], p[2] = p[2], p[0]
				}
				var want []fvg.Gap
				if tc.accept {
					want = []fvg.Gap{{First: 0, Middle: 1, ConfirmedAt: 2, Lower: tc.lower, Upper: tc.upper, Direction: direction}}
				}
				equal(t, detect(t, p, p, 1), want)
				for _, w := range []float64{0, math.SmallestNonzeroFloat64, math.Nextafter(1, 0), 1, math.Nextafter(1, 2)} {
					assertOracle(t, p, p, w)
				}
			}
		})
	}
}

// TestFVG_ThresholdBoundaryMatrix crosses signed zeros, subnormals, normal boundaries and extrema.
// Every ordered endpoint pair is checked in both temporal directions at adjacent finite thresholds.
func TestFVG_ThresholdBoundaryMatrix(t *testing.T) {
	const smallestNormal = 0x1p-1022
	values := []float64{
		-math.MaxFloat64, -math.Nextafter(math.MaxFloat64, 0), -0x1p1023,
		-2, -1, -math.Ldexp(1, -54), -smallestNormal,
		-math.Nextafter(smallestNormal, 0), -math.SmallestNonzeroFloat64,
		math.Copysign(0, -1), 0, math.SmallestNonzeroFloat64,
		math.Nextafter(smallestNormal, 0), smallestNormal, math.Ldexp(1, -54),
		math.Nextafter(1, 0), 1, math.Nextafter(1, 2), 2,
		0x1p1023, math.Nextafter(math.MaxFloat64, 0), math.MaxFloat64,
	}
	for _, first := range values {
		for _, third := range values {
			p := []float64{first, 0, third}
			assertOracle(t, p, p, 0)
			for _, threshold := range neighboringThresholds(min(first, third), max(first, third)) {
				assertOracle(t, p, p, threshold)
			}
		}
	}
}
