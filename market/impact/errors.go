// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact defines stable admission and access failure categories.
// This file is the sole sentinel source and preserves row identity in wrapped errors.
package impact

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a missing context interface.
	// Before options or ledger inspection; a typed-nil implementation is unsupported.
	ErrNilContext = errors.New("impact: nil context")
	// ErrOptions identifies invalid horizon, age or cut.
	// Horizon must be positive, age in [0,Horizon), and cut nonnegative.
	ErrOptions = errors.New("impact: invalid horizon or age")
	// ErrOrder identifies invalid side or intended lots.
	// Side must be Buy or Sell and intended lots must be positive.
	ErrOrder = errors.New("impact: invalid order")
	// ErrNilInput identifies an omitted ledger.
	// A non-nil empty slice instead describes a known zero-fill attempt.
	ErrNilInput = errors.New("impact: omitted fill ledger")
	// ErrLimit identifies an inadmissible ledger extent.
	// Reject before result allocation when count or byte representation is inadmissible.
	ErrLimit = errors.New("impact: ledger too large")
	// ErrClock identifies invalid execution or quote clocks or age.
	// Includes stale event age and availability after the applicable boundary.
	ErrClock = errors.New("impact: inconsistent timestamps")
	// ErrQuote identifies invalid prices or mark presence.
	// Includes a nonzero absent mark and a present mark on a pending row.
	ErrQuote = errors.New("impact: invalid quote")
	// ErrSequence identifies invalid sequence or delivery order.
	// Sequence must be positive and increasing; delivery time cannot decrease.
	ErrSequence = errors.New("impact: invalid fill order")
	// ErrFill identifies nonpositive execution price or quantity.
	// Check before quantity accumulation or horizon computation.
	ErrFill = errors.New("impact: invalid fill")
	// ErrOverfill identifies quantity exceeding the remaining intention.
	// Compare with the remaining request to avoid unsigned sum overflow.
	ErrOverfill = errors.New("impact: lots exceed order")
	// ErrOverflow identifies an unrepresentable horizon boundary.
	// Check before adding the positive horizon; wide prices are not this error.
	ErrOverflow = errors.New("impact: horizon overflow")
	// ErrNilResult identifies a nil result receiver.
	// At classifies it before attempting any index access.
	ErrNilResult = errors.New("impact: nil result")
	// ErrIndex identifies an invalid row index.
	// At returns a zero Row; no indexing or rational copy is attempted.
	ErrIndex = errors.New("impact: row out of range")
)

// rowError preserves the error category and original ledger coordinate.
// The wrapper preserves errors.Is even when several rows have the same failure.
//
// Inputs:
//   - i is the original zero-based index; err is the first detected sentinel.
//
// Returns:
//   - a wrapped diagnostic; no error-string parsing is required.
//
// Complexity:
//   - O(1) in ledger length, with bounded index formatting.
func rowError(i int, err error) error {
	// Keep the original sentinel in the error chain, not only in formatted text.
	return fmt.Errorf("impact: fill[%d]: %w", i, err)
}
