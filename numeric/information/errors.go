// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information classifies histogram admission and reduction failures.
// This file is the sole source of sentinel identities; callers use errors.Is.
package information

import "errors"

var (
	// ErrNilContext identifies a missing context interface before admission.
	// A usable context is required even for one-bin or otherwise invalid inputs.
	ErrNilContext = errors.New("information: nil context")
	// ErrShape identifies unequal or nonpositive histogram lengths.
	// Shape is checked after initial context admission and before resource admission.
	ErrShape = errors.New("information: incompatible histograms")
	// ErrBudget identifies a nonpositive bin limit, excessive bin count or
	// unrepresentable output payload bytes; it is checked before any count scan.
	// The byte check covers the sole contribution payload, not allocator overhead.
	// It is not a guarantee against operating-system or runtime memory exhaustion.
	ErrBudget = errors.New("information: bin limit")
	// ErrEmptyMass identifies a zero total after both exact scans succeed.
	// Left takes precedence over right, and the wrapped diagnostic names the side.
	// A zero count in an otherwise positive histogram is never this error.
	ErrEmptyMass = errors.New("information: zero total")
	// ErrExactRange identifies the first count that exceeds the remaining exact range.
	// The wrapped diagnostic identifies side and original index, left before right.
	// The count is rejected before addition; neither uint64 overflow nor rounding occurs.
	ErrExactRange = errors.New("information: count precision")
	// ErrNumeric identifies an invalid computed contribution or final reduction.
	// Negative, nonfinite, or out-of-range totals are rejected without clipping;
	// a contribution failure also identifies the original bin in its diagnostic.
	// This is a defensive arithmetic invariant, not a tolerance for suppressing
	// small positive signals; callers must not publish a replacement zero.
	ErrNumeric = errors.New("information: invalid reduction")
)
