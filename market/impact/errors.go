// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a missing context interface.
	ErrNilContext = errors.New("impact: nil context")
	// ErrOptions identifies invalid horizon, age or cut.
	ErrOptions = errors.New("impact: invalid horizon or age")
	// ErrOrder identifies invalid side or intended lots.
	ErrOrder = errors.New("impact: invalid order")
	// ErrNilInput identifies an omitted ledger.
	ErrNilInput = errors.New("impact: omitted fill ledger")
	// ErrLimit identifies an inadmissible ledger extent.
	ErrLimit = errors.New("impact: ledger too large")
	// ErrClock identifies invalid execution or quote clocks or age.
	ErrClock = errors.New("impact: inconsistent timestamps")
	// ErrQuote identifies invalid prices or mark presence.
	ErrQuote = errors.New("impact: invalid quote")
	// ErrSequence identifies invalid sequence or delivery order.
	ErrSequence = errors.New("impact: invalid fill order")
	// ErrFill identifies nonpositive execution price or quantity.
	ErrFill = errors.New("impact: invalid fill")
	// ErrOverfill identifies quantity exceeding the remaining intention.
	ErrOverfill = errors.New("impact: lots exceed order")
	// ErrOverflow identifies an unrepresentable horizon boundary.
	ErrOverflow = errors.New("impact: horizon overflow")
	// ErrNilResult identifies a nil result receiver.
	ErrNilResult = errors.New("impact: nil result")
	// ErrIndex identifies an invalid row index.
	ErrIndex = errors.New("impact: row out of range")
)

// rowError preserves the error category and original ledger coordinate.
func rowError(i int, err error) error { return fmt.Errorf("impact: fill[%d]: %w", i, err) }
