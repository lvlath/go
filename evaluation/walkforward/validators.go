// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward validates chronological admission before allocating results.
// This file owns context polling, resource admission and original-row error precedence.
package walkforward

import (
	"context"
	"fmt"
	"math"
)

const (
	// contextStride bounds the number of rows between checks in each linear pass.
	contextStride = 256
	// admissionByteSize is the four one-byte fields of Admission on supported gc targets.
	// Their alignment and aggregate size are checked independently of the hot path.
	admissionByteSize = 4
	// rowErrorFormat attaches the original zero-based source index to a sentinel.
	rowErrorFormat = "walkforward: row %d: %w"
)

// checkContext observes cancellation at an explicit pipeline checkpoint.
// It preserves the original error category rather than translating a deadline to cancellation.
// Implementation: inspect Err once and wrap an observed error with the package operation.
// Inputs: ctx, a usable non-nil context admitted by Split.
// Returns: nil for an active context, otherwise an error preserving ctx.Err through errors.Is.
// Determinism: one Err call per checkpoint; time of external cancellation is caller-owned.
// Complexity: O(1) package work, excluding implementation-specific context costs.
// Notes: no cancellation check may replace an earlier observed structural error.
// AI-Hints: do not use a select on Done in addition to Err; it changes observable polling.
func checkContext(ctx context.Context) error {
	// Preserve the exact cause returned by the supplied context.
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("walkforward: %w", err)
	}
	// The context was active at this checkpoint.
	return nil
}

// validateWindow admits the schedule and output resource requirements in precedence order.
// Direct comparisons preserve the full signed time domain without duration arithmetic.
// Implementation:
//   - Reject empty/reversed periods or overlapping neighboring intervals.
//   - Reject an invalid or exceeded caller row limit.
//   - Bound output bytes by dividing the maximum int before any multiplication.
//
// Inputs: window, an explicit configuration; count, a nonnegative input length from len.
// Returns: nil iff structural and resource admission succeeds.
// Errors: ErrWindow, ErrLimit, ErrSize in exactly that order.
// Determinism: fixed boolean comparisons; no row access or context polling.
// Complexity: Time O(1), Space O(1).
// Notes: size representability does not imply physical memory availability.
// AI-Hints: do not compute time differences or allocate an output to discover its size.
func validateWindow(window Window, count int) error {
	// Strict inner endpoints guarantee nonempty periods. Non-strict adjacency permits empty gaps.
	if window.Start >= window.TrainEnd ||
		window.TrainEnd > window.CalibrationStart ||
		window.CalibrationStart >= window.CalibrationEnd ||
		window.CalibrationEnd > window.TestStart ||
		window.TestStart >= window.TestEnd {
		return ErrWindow
	}
	// The explicit caller limit applies even to empty and out-of-window observations.
	if window.MaxRows <= 0 || count > window.MaxRows {
		return ErrLimit
	}
	// Division first prevents overflow in the hypothetical result payload multiplication.
	if count > math.MaxInt/admissionByteSize {
		return ErrSize
	}
	// All preallocation gates passed; actual allocation happens after full row validation.
	return nil
}

// validateRows checks every source row before classification or output allocation.
// The first bad row wins; within a row identity wins over mask and then time errors.
// Implementation:
//   - Poll at each block start, before reading the corresponding row.
//   - Compare with the immediate predecessor when present.
//   - Validate disabled timestamps and strict risk/label time dependencies.
//
// Inputs: admitted ctx; rows, read-only caller-owned observations of admitted length.
// Returns: nil after the full scan, or the first observed wrapped row/context error.
// Errors: ErrOrder, ErrMask, ErrTime, and the original ctx.Err category.
// Determinism: ascending original index; order, mask, time precedence per row.
// Complexity: Time O(n), Space O(1); no result allocation.
// Notes: no range-dependent skip, including rows outside the configured window.
// AI-Hints: never reject ready late features here; their lateness is an admission reason.
func validateRows(ctx context.Context, rows []Observation) error {
	// Visit indices rather than range-copying a row before its cancellation checkpoint.
	for i := range rows {
		// Poll before touching the first row of each logical block.
		if i%contextStride == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// Borrow the current record only after a required checkpoint succeeds.
		row := rows[i]
		// No predecessor exists at index zero; every other identity must strictly increase.
		if i > 0 {
			prev := rows[i-1]
			// Key ordering is local to the equal-Issue group; no timestamp arithmetic is needed.
			if row.Issue < prev.Issue || (row.Issue == prev.Issue && row.Key <= prev.Key) {
				return fmt.Errorf(rowErrorFormat, i, ErrOrder)
			}
		}
		// A disabled component cannot silently transport a timestamp, even a negative one.
		if (!row.FeaturesReady && row.FeaturesAt != 0) || (!row.LabelReady && row.LabelAt != 0) {
			return fmt.Errorf(rowErrorFormat, i, ErrMask)
		}
		// Endpoints and ready outcomes must follow the issue; early outcomes remain legal.
		if row.HorizonEnd <= row.Issue || (row.LabelReady && row.LabelAt <= row.Issue) {
			return fmt.Errorf(rowErrorFormat, i, ErrTime)
		}
	}
	// The facade performs the separate allocation-boundary context check.
	return nil
}
