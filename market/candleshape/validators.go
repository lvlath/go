// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape admits finite closed observations and aligned batch dimensions.
// This file owns validation order; it never performs numerical morphology or reads masked rows.
package candleshape

import (
	"context"
	"math"
)

// validateSeries admits a context and the shared index grid before any row access.
// It is common to row-oriented and column-oriented facades, including empty inputs.
//
// Implementation:
//   - Stage 1: reject a nil interface, then check cancellation.
//   - Stage 2: verify mask length whenever a mask is present.
//   - Stage 3: admit the index grid; leave OHLC validation to the scan.
//
// Inputs:
//   - ctx: context interface; arbitrary typed-nil implementations are unsupported.
//   - n: nonnegative length of the authoritative row or opening-price column.
//   - valid: optional read-only mask, nil or length n.
//
// Returns:
//   - nil for an admitted grid, including n=0.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrShape in precisely that order.
//
// Determinism:
//   - No input element is inspected during admission.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - An empty but non-nil mask is present, not shorthand for all-valid.
func validateSeries(ctx context.Context, n int, valid []bool) error {
	if ctx == nil {
		return ErrInput // Calling Err on a nil interface is not allowed.
	}
	if err := ctx.Err(); err != nil {
		return err // Cancellation has priority over malformed dimensions.
	}
	if valid != nil && len(valid) != n {
		return ErrShape // Require exact alignment even for all-false masks.
	}
	return nil
}

// maxShapeBytes conservatively bounds a Shape's payload including alignment
// padding on the supported 32-bit and 64-bit Go targets.
const maxShapeBytes = 32

// maxShapeRows bounds column output payload bytes using maxShapeBytes.
// A single []Bar already implies this bound; independent columns do not.
// The limit is portable and conservative, not a promise of available memory.
const maxShapeRows = math.MaxInt / maxShapeBytes

// validateColumns checks whether all remaining price columns share the open-column grid.
// Length-only admission does not access any price or infer alignment from timestamps.
//
// Inputs:
//   - n: admitted opening-price column length; high, low, closePrices: read-only columns.
//
// Returns:
//   - nil when each column has exactly n elements, including zero.
//
// Errors:
//   - ErrShape on any mismatch or output-size overflow, after context and mask admission.
//
// Determinism:
//   - All lengths must agree; no shortest-column truncation or broadcasting.
//
// Complexity:
//   - Time O(1), Space O(1).
func validateColumns(n int, high, low, closePrices []float64) error {
	if len(high) != n || len(low) != n || len(closePrices) != n || n > maxShapeRows {
		return ErrShape
	}
	return nil
}

// finite admits exactly the finite binary64 price domain, including both signed zeros.
// Its result does not claim that a later floating-point difference is representable.
//
// Inputs:
//   - x: one price in caller-selected units.
//
// Returns:
//   - true for finite values; false for NaN or either infinity.
//
// Complexity:
//   - Time O(1), Space O(1).
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// validateBar checks numeric admission before geometric order for one present bar.
// Direct endpoint comparisons avoid overflow even at opposite finite extremes.
//
// Implementation:
//   - Stage 1: require all four prices to be finite.
//   - Stage 2: require Open and Close to lie within the inclusive Low/High bounds.
//   - Stage 3: admit the bar without altering a price or signed-zero bit.
//
// Inputs:
//   - b: value-copy of one closed, unmasked observation.
//
// Returns:
//   - nil for ordered finite geometry, including flat and negative-price bars.
//
// Errors:
//   - ErrValue for a nonfinite field; ErrOHLC for any invalid order after that check.
//
// Determinism:
//   - Nonfinite data takes priority over geometry within the same row.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Do not validate via High-Low or sort the four prices: both can hide invalid input.
func validateBar(b Bar) error {
	if !finite(b.Open) || !finite(b.High) || !finite(b.Low) || !finite(b.Close) {
		return ErrValue // Comparisons with NaN cannot establish physical geometry.
	}
	if b.Low > b.Open || b.Open > b.High || b.Low > b.Close || b.Close > b.High {
		return ErrOHLC // These inclusive bounds also reject an inverted range.
	}
	return nil
}
