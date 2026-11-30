// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands defines stable error categories for the public batch boundary.
// This file owns sentinel identities; diagnostic text is not an error protocol.
package bbands

import "errors"

var (
	// ErrNilContext rejects a nil context before inspecting options or observations.
	// A canceled or expired non-nil context instead returns its own ctx.Err().
	// Callers classify this category with errors.Is; the result is always nil.
	ErrNilContext = errors.New("bbands: nil context")

	// ErrInvalidOption rejects an invalid period, DDOF, or multiplier before allocation.
	// It also applies to empty histories; a period greater than input length is not invalid.
	// The wrapped diagnostic may identify the failing field but is not a machine protocol.
	ErrInvalidOption = errors.New("bbands: invalid option")

	// ErrNonFinite rejects NaN and either infinity anywhere in the input history.
	// Negative and zero finite values are permitted; undefined derivative masks are not errors.
	// A wrapped diagnostic identifies the first invalid observation encountered in index order.
	ErrNonFinite = errors.New("bbands: non-finite observation")

	// ErrOverflow rejects an out-of-range defined output or result size atomically.
	// Exact channels outside [-MaxFloat64, MaxFloat64] fail even if endpoint rounding
	// could produce a finite value; large internal widths and underflow are not errors alone.
	// No completed prefix is returned when a later window overflows.
	ErrOverflow = errors.New("bbands: output or size overflow")
)
