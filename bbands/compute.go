// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands schedules current-inclusive windows and fills independent result channels.
// This file owns mask decisions and private publication, not the arithmetic representation.
package bbands

import (
	"context"
	"fmt"
)

// computeWindows processes complete windows in increasing end-index order.
// Each reduction uses only the current window; scratch is reused without cross-call state.
//
// Implementation:
//   - Stage 1: Initialize reusable exact moments and rounding state for validated options.
//   - Stage 2: Poll and reduce each full window, selecting the constant or nonconstant law.
//   - Stage 3: Return on the first error; Compute alone publishes the completed result.
//
// Inputs:
//   - validated finite x, active ctx, validated opts with Period<=len(x), private out.
//
// Returns:
//   - nil, a context error, or wrapped ErrOverflow with the failing window index.
//
// Determinism:
//   - end indices and both moment passes ascend; no future samples enter a window.
//
// Complexity:
//   - Time O((n-P+1)*P), bounded scratch O(1) plus the preallocated O(n) result.
//
// Notes:
//   - out may be partially filled on error but remains private and must be discarded.
//
// AI-Hints:
//   - do not derive constancy from rounded bands, or publish out before final validation.
func computeWindows(ctx context.Context, x []float64, opts Options, out *Result) error {
	// Stage 1: Own all reusable arithmetic scratch within this invocation.
	var m moments
	r := newRounding(opts)
	// Stage 2: Begin at the first complete window, leaving warmup untouched.
	for i := opts.Period - 1; i < len(x); i++ {
		// Poll at each window boundary, in addition to checks inside the numerical passes.
		if err := ctx.Err(); err != nil {
			return err
		}
		// The slice includes x[i] but no future observation; slicing does not copy input.
		if err := m.exact(ctx, x[i-opts.Period+1:i+1]); err != nil {
			return err
		}
		// Exact centered squared sum is zero if and only if the entire window is constant.
		if m.squares.Sign() == 0 {
			publishConstant(out, i, x[i])
			continue // No division by width or square-root interval is needed.
		}
		// Prepare one shared unrounded center, deviation and width for all five channels.
		r.prepare(&m)
		if err := publishWindow(out, i, &m, r); err != nil {
			return fmt.Errorf("window ending at %d: %w", i, err)
		}
	}
	return nil // The facade still checks context before transferring ownership.
}

// publishConstant follows the exact zero-dispersion law.
// Canonical exact zero is positive zero even if the caller supplies negative zero.
//
// Implementation:
//   - Stage 1: Normalize exact zero, fill the three equal bands, set independent masks.
//
// Inputs:
//   - private zero-initialized out at i and the common finite observation value.
//
// Returns:
//   - no value; writes only index i, with PercentB undefined and Bandwidth zero.
//
// Errors:
//   - none; a constant finite input already represents all defined outputs exactly.
//
// Determinism:
//   - a pure function of the common observation value.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - BandwidthValid is true for a positive constant even though its payload is zero.
func publishConstant(out *Result, i int, value float64) {
	// Signed input zero represents the same exact mathematical constant as positive zero.
	if value == 0 {
		value = 0
	}
	// All bands equal the exact common observation, with no multiplier arithmetic required.
	out.Middle[i], out.Upper[i], out.Lower[i] = value, value, value
	out.Valid[i] = true               // A constant full window still defines all three bands.
	out.BandwidthValid[i] = value > 0 // Relative width is defined only at a positive center.
	// Leave the fresh derivative payloads at +0 and PercentBValid false.
}

// publishWindow materializes all defined channels from the same exact moments.
// Bandwidth readiness depends on the exact numerator sign, not rounded Middle.
//
// Implementation:
//   - Stage 1: Certify Middle, Upper and Lower independently.
//   - Stage 2: Certify PercentB using the unrounded deviation and positive width.
//   - Stage 3: Certify Bandwidth only for positive exact mean, then set readiness.
//
// Inputs:
//   - private out at i, nonconstant exact m and prepared rounding state r.
//
// Returns:
//   - nil or ErrOverflow; no partially populated result escapes Compute.
//
// Determinism:
//   - channel evaluation follows Middle, Upper, Lower, PercentB, Bandwidth.
//
// Complexity:
//   - bounded O(1) arithmetic operations and scratch per window, including exact fallback.
//
// Notes:
//   - a finite rounded zero is a valid result when the exact expression is defined.
//
// AI-Hints:
//   - never compute width by subtracting the values written to out.Upper and out.Lower.
func publishWindow(out *Result, i int, m *moments, r *rounding) error {
	var err error
	// Stage 1: Round each band independently; do not form the bands from rounded Middle.
	if out.Middle[i], err = r.band(m, middleChannel); err != nil {
		return err
	}
	if out.Upper[i], err = r.band(m, upperChannel); err != nil {
		return err
	}
	if out.Lower[i], err = r.band(m, lowerChannel); err != nil {
		return err
	}
	// Stage 2: Positive exact dispersion guarantees a nonzero mathematical denominator.
	if out.PercentB[i], err = r.percent(m); err != nil {
		return err
	}
	// Stage 3: Only a strictly positive exact center permits division for Bandwidth.
	if m.mean.Sign() > 0 {
		if out.Bandwidth[i], err = r.bandwidth(m); err != nil {
			return err // A defined but unrepresentable width ratio is a batch failure.
		}
		out.BandwidthValid[i] = true
	}
	// Commit readiness only after all required channel calculations succeed.
	out.Valid[i], out.PercentBValid[i] = true, true
	return nil
}
