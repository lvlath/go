// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape exposes scalar and index-preserving batch facades.
// This file maps caller-owned row or column storage into the same numerical kernel.
package candleshape

import (
	"context"
	"fmt"
)

// Describe computes the normalized morphology of one closed OHLC observation.
// Each proportion is the nearest-even binary64 to the corresponding exact ratio.
//
// Implementation:
//   - Stage 1: validate finiteness, then OHLC ordering.
//   - Stage 2: classify flat bars and compute exact direction and proportions.
//   - Stage 3: return a detached value with canonical positive zeros.
//
// Behavior highlights:
//   - Opposite extreme prices and subnormals are admitted, not clamped.
//   - A successful flat bar has Valid=true and Defined=false.
//
// Inputs:
//   - b: finite closed OHLC in common price units, copied by value.
//
// Returns:
//   - Shape: Valid=true on success; Shape{} on any error.
//
// Errors:
//   - ErrValue: any nonfinite price, before geometry.
//   - ErrOHLC: prices outside the declared range or inverted range.
//
// Determinism:
//   - Original Open/Close comparison determines Direction; ties round to even.
//
// Complexity:
//   - Time O(1), space O(1) for binary64; fixed-width fallback, no heap work buffers.
//
// Notes:
//   - Independent concurrent calls are safe; source completion is caller-owned.
//
// AI-Hints:
//   - Do not infer Direction from Body or force the three rounded ratios to sum to one.
func Describe(b Bar) (Shape, error) {
	// Admit the price domain before computing any difference.
	if err := validateBar(b); err != nil {
		return Shape{}, err
	}
	// The validated kernel cannot fail on a finite, ordered bar.
	return describeValidated(b), nil
}

// Series computes one morphology row per input index, optionally skipping absent bars.
// It never reads masked OHLC fields and publishes no partial result on error.
//
// Implementation:
//   - Stage 1: admit context, cancellation state, and mask length in that order.
//   - Stage 2: allocate detached output and scan ascending indices, polling cancellation.
//   - Stage 3: check cancellation again before publishing the complete slice.
//
// Behavior highlights:
//   - A nil mask admits every row; a false entry produces Shape{} without validation.
//   - A correct empty input returns a non-nil empty slice.
//
// Inputs:
//   - ctx: non-nil context; arbitrary typed-nil implementations are unsupported.
//   - bars: caller-owned closed observations; no concurrent mutation during the call.
//   - valid: nil or exactly len(bars) booleans; no concurrent mutation during the call.
//
// Returns:
//   - []Shape: caller-owned, detached, index-preserving; nil on any error.
//
// Errors:
//   - ErrInput: nil context.
//   - ctx.Err(): cancellation/deadline at admission, every 256 rows, or publication.
//   - ErrShape: non-nil mask length differs from bars.
//   - ErrValue, ErrOHLC: first invalid admitted row; wrapped with its zero-based index.
//
// Determinism:
//   - Ascending input order, identical scalar arithmetic, no historical dependency.
//
// Complexity:
//   - Time O(n), output O(n), auxiliary space O(1); one output allocation for nonempty success.
//
// Notes:
//   - No input retention or mutation; read-only shared inputs support concurrent calls.
//   - Cancellation is cooperative, not a hard real-time deadline.
//
// AI-Hints:
//   - Do not compact the slice, validate skipped bars, or publish partially filled results.
func Series(ctx context.Context, bars []Bar, valid []bool) ([]Shape, error) {
	// Validate context and dimensions before allocating or reading data.
	if err := validateSeries(ctx, len(bars), valid); err != nil {
		return nil, err
	}
	// The reader is invoked only for admitted rows, never for masked payloads.
	return seriesValidated(ctx, len(bars), valid, func(i int) Bar { return bars[i] })
}

// DescribeOHLC computes a shape directly from four scalar prices.
// It avoids constructing a named Bar at call sites that already have separate fields.
//
// Implementation:
//   - Stage 1: assemble a Bar by value in open, high, low, close order.
//   - Stage 2: delegate all validation and arithmetic to Describe.
//   - Stage 3: publish its Shape or zero value on failure unchanged.
//
// Behavior highlights:
//   - The wrapper is allocation-free on admitted inputs; no price is rescaled.
//
// Inputs:
//   - open, high, low, closePrice: finite prices of one completed observation in common units.
//
// Returns:
//   - Shape: identical to Describe for the assembled Bar, including both readiness flags.
//
// Errors:
//   - ErrValue before ErrOHLC, with the same semantics as Describe.
//
// Determinism:
//   - Same independent nearest-even ratios and original Open/Close comparison as Describe.
//
// Complexity:
//   - Time O(1), Space O(1) for binary64; no input allocation.
//
// Notes:
//   - No validation of timestamps, instrument identity or bar completion is implied.
//
// AI-Hints:
//   - Keep the argument order OHLC; swapping High and Low is not normalization.
func DescribeOHLC(open, high, low, closePrice float64) (Shape, error) {
	return Describe(Bar{Open: open, High: high, Low: low, Close: closePrice})
}

// SeriesOHLC computes index-aligned morphology directly from four price columns.
// It is intended for column-oriented market data without an intermediate []Bar copy.
//
// Implementation:
//   - Stage 1: validate context, mask length and equality of all column lengths.
//   - Stage 2: invoke the shared series kernel with an index-based column reader.
//   - Stage 3: return the detached output only after the final cancellation check.
//
// Behavior highlights:
//   - A false mask entry prevents reading any of the four prices at that index.
//   - Empty aligned columns yield a non-nil empty slice; nil and empty columns
//     are equivalent only when their lengths match.
//
// Inputs:
//   - ctx: non-nil active context, as in Series.
//   - open, high, low, closePrices: read-only equal-length price columns, already aligned.
//   - valid: nil for all present, otherwise exactly len(open) booleans.
//
// Returns:
//   - []Shape: one detached row per input index; nil on any error.
//
// Errors:
//   - ErrInput or ctx.Err(): context admission before any dimension checks.
//   - ErrShape: mask mismatch, column mismatch or portable output-size overflow.
//   - ErrValue, ErrOHLC: first invalid admitted row, wrapped with its index.
//   - ctx.Err(): cancellation at the shared kernel checkpoints.
//
// Determinism:
//   - Ascending source index, bit-identical to Series on equivalent Bar values.
//
// Complexity:
//   - Time O(n), Space O(n) output and O(1) auxiliary; no transposition allocation.
//
// Notes:
//   - Column aliases are permitted for read-only input; concurrent mutation is unsupported.
//   - Length agreement does not establish temporal alignment or common price units.
//   - The conservative output payload bound is math.MaxInt/32 rows; runtime OOM is not recovered.
//
// AI-Hints:
//   - Do not zip to the shortest column or validate masked prices to repair a bad feed.
func SeriesOHLC(ctx context.Context, open, high, low, closePrices []float64, valid []bool) ([]Shape, error) {
	n := len(open) // The opening-price column defines the original index grid.
	if err := validateSeries(ctx, n, valid); err != nil {
		return nil, err // Preserve context and mask precedence.
	}
	if err := validateColumns(n, high, low, closePrices); err != nil {
		return nil, fmt.Errorf("candleshape: OHLC column dimensions open=%d high=%d low=%d close=%d: %w", n, len(high), len(low), len(closePrices), err)
	}
	// Assemble only the current admitted row; the callback retains no input after return.
	return seriesValidated(ctx, n, valid, func(i int) Bar {
		return Bar{Open: open[i], High: high[i], Low: low[i], Close: closePrices[i]}
	})
}

// Analyze wraps the complete index-aligned Series artifact in a nilable Result.
// This is the object-oriented batch facade for applications that need indexed queries or copies.
//
// Implementation:
//   - Stage 1: delegate input admission to Series.
//   - Stage 2: let Series compute the complete detached slice.
//   - Stage 3: transfer that slice into a Result without copying its rows.
//
// Behavior highlights:
//   - A successful empty input returns a non-nil Result with non-nil empty Shapes.
//
// Inputs:
//   - ctx, bars, valid: the same context, closed OHLC rows and optional mask as Series.
//
// Returns:
//   - *Result: caller-owned artifact; nil on any failure, never partial.
//
// Errors:
//   - All Series errors, unchanged, including cancellation and indexed row errors.
//
// Determinism:
//   - Result.Shapes is exactly the Series output in input-index order.
//
// Complexity:
//   - Time O(n), Space O(n) output plus one constant-size result header.
//
// Notes:
//   - Use Series when only a slice is needed; no result header is then allocated.
//
// AI-Hints:
//   - IsNil describes the pointer, not whether any candle is measurable.
func Analyze(ctx context.Context, bars []Bar, valid []bool) (*Result, error) {
	rows, err := Series(ctx, bars, valid) // Keep the existing facade as the admission authority.
	if err != nil {
		return nil, err // No partial artifact survives a rejected batch.
	}
	return &Result{Shapes: rows}, nil // Transfer ownership without a second slice allocation.
}

// AnalyzeOHLC returns a nilable morphology artifact from aligned OHLC columns.
// It combines the zero-transposition column facade with Result's query and copy methods.
//
// Implementation:
//   - Stage 1: delegate context and dimension admission to SeriesOHLC.
//   - Stage 2: compute one complete, index-preserving slice.
//   - Stage 3: publish the slice inside a Result without duplicating its backing array.
//
// Behavior highlights:
//   - Masked, flat, measurable and empty observations retain SeriesOHLC semantics.
//
// Inputs:
//   - ctx, open, high, low, closePrices, valid: identical to SeriesOHLC.
//
// Returns:
//   - *Result: detached artifact on success, nil on any error.
//
// Errors:
//   - All SeriesOHLC errors, unchanged; no additional error category.
//
// Determinism:
//   - Same source order and exact ratios as SeriesOHLC and Analyze on equivalent rows.
//
// Complexity:
//   - Time O(n), Space O(n) output plus a constant-size result header.
//
// Notes:
//   - Column buffers are not retained; Shapes can be consumed without a conversion copy.
//
// AI-Hints:
//   - Use SeriesOHLC for a bare slice; never replace mask positions with compacted indices.
func AnalyzeOHLC(ctx context.Context, open, high, low, closePrices []float64, valid []bool) (*Result, error) {
	rows, err := SeriesOHLC(ctx, open, high, low, closePrices, valid)
	if err != nil {
		return nil, err // Preserve sentinel identity and the atomic failure boundary.
	}
	return &Result{Shapes: rows}, nil
}
