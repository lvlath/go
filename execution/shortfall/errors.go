// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall declares the stable admission error classes.
// Cancellation preserves the original context error.
package shortfall

import "errors"

var (
	// ErrNilContext reports the context interface is nil.
	// It is checked before any policy or source fields.
	ErrNilContext = errors.New("shortfall: nil context")
	// ErrOptions reports the time policy, positive scale or completeness timing is invalid.
	// Policy admission precedes resource and source validation.
	ErrOptions = errors.New("shortfall: invalid horizon or grid")
	// ErrOrder reports the side or intended quantity is invalid.
	// No direction or quantity is inferred.
	ErrOrder = errors.New("shortfall: invalid intent")
	// ErrQuote reports a benchmark violates clocks, age, spread or presence.
	// Both decision and terminal witnesses use this class.
	ErrQuote = errors.New("shortfall: invalid benchmark")
	// ErrFill reports an execution violates clocks, price or positive quantity.
	// EndNS is exclusive for execution events.
	ErrFill = errors.New("shortfall: invalid fill")
	// ErrSequence reports the delivery key is not positive and strictly increasing, or delivery time regresses.
	// Event time need not increase.
	ErrSequence = errors.New("shortfall: invalid source order")
	// ErrOverfill reports the next fill exceeds the remaining intended lots.
	// The comparison occurs before unsigned addition.
	ErrOverfill = errors.New("shortfall: excess quantity")
	// ErrFee reports an unavailable fee carries a nonzero payload.
	// Negative known charges are valid rebates.
	ErrFee = errors.New("shortfall: invalid fee mask")
	// ErrResource reports the ledger exceeds impact.MaxFills.
	// The limit is on rows, not aggregate quantity.
	ErrResource = errors.New("shortfall: input limit")
)
