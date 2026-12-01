// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg validates numerical inputs and deterministic error precedence.
// This file separates admissible price geometry from the event-detection kernel.
package fvg

import (
	"context"
	"fmt"
	"math"
)

// cancellationStride bounds the number of records between explicit context polls.
// Each linear pass starts with its own poll and checks again before publication.
const cancellationStride = 1024

// finite checks whether a binary64 value belongs to the finite numerical domain.
// Both signs, signed zero and subnormal prices are valid; NaN and infinities are not.
//
// Implementation:
//   - Stage 1: reject NaN, which cannot participate in ordered geometry.
//   - Stage 2: reject either infinity without applying a sign restriction.
//
// Inputs:
//   - v: price or option value before domain-specific sign constraints.
//
// Returns:
//   - bool: true exactly for finite binary64 values.
//
// Errors:
//   - None; the owning validator assigns the appropriate sentinel.
//
// Determinism:
//   - Pure floating-point classification.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Do not use v > 0 as a finiteness test; negative prices are legitimate.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// validate applies global category precedence before any event allocation.
// Two price passes ensure that a nonfinite value anywhere outranks invalid bar geometry.
//
// Implementation:
//   - Stage 1: validate context, width policy, slice lengths and presence.
//   - Stage 2: verify every high and low is finite, including short and middle bars.
//   - Stage 3: verify low <= high for every bar and poll context before delegation.
//
// Behavior highlights:
//   - Unequal lengths outrank nil slices; equal non-nil empty slices are valid.
//   - Nonfinite prices outrank ErrBar globally, not only within one bar.
//   - Within a category, the earliest index wins; high is checked before low.
//
// Inputs:
//   - ctx: possibly nil or canceled context.
//   - high, low: caller-owned, read-only slices to validate.
//   - opts: value-copy minimum width policy.
//
// Returns:
//   - error: nil if validated, otherwise the first classified failure or observed cancellation.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrInvalidOption, ErrShape, ErrNilInput, ErrNonFinite, ErrBar.
//   - Price and geometry failures wrap the sentinel with the offending field or index.
//
// Determinism:
//   - Category precedence, then ascending bar index and high-before-low within a bar.
//
// Complexity:
//   - Time O(n), Space O(1) on success; an indexed diagnostic may allocate on failure.
//
// Notes:
//   - No early successful return for n < 3; invalid short histories must fail.
//
// AI-Hints:
//   - Do not fuse the finite and geometry passes: that changes mixed-error precedence.
//   - Do not inspect context through reflection; the context interface must be usable by the caller.
func validate(ctx context.Context, high, low []float64, opts Options) error {
	// Check the interface before invoking any context methods or reading inputs.
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	// Reject invalid policy before examining any data; signed zero is nonnegative.
	if !finite(opts.MinimumWidth) || opts.MinimumWidth < 0 {
		return ErrInvalidOption
	}

	// Shape is checked before nilness to preserve the public category ordering.
	if len(high) != len(low) {
		return ErrShape
	}
	if high == nil || low == nil {
		return ErrNilInput
	}

	// First pass: inspect all finite prices in the original order.
	for i, h := range high {
		if i%cancellationStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Check high before low for deterministic field diagnostics at the same index.
		if !finite(h) {
			return fmt.Errorf("high[%d]: %w", i, ErrNonFinite)
		}
		if !finite(low[i]) {
			return fmt.Errorf("low[%d]: %w", i, ErrNonFinite)
		}
	}

	// Second pass: ordered comparisons are now valid on every price pair.
	for i, h := range high {
		if i%cancellationStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Equal endpoints are valid zero-range bars, not invalid geometry.
		if low[i] > h {
			return fmt.Errorf("bar[%d]: %w", i, ErrBar)
		}
	}

	// Check the transition into the computation stage, even when both passes were empty.
	return ctx.Err()
}
