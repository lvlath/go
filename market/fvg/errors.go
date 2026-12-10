// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg defines stable failure categories for causal gap detection.
// This file centralizes sentinel identity; callers classify errors with errors.Is.
package fvg

import "errors"

var (
	// ErrNilContext identifies an absent context interface before any input access.
	// Use context.Background for an uninterrupted operation, rather than a nil context.
	ErrNilContext = errors.New("fvg: nil context")

	// ErrNilInput identifies a nil high or low slice after shape validation.
	// A non-nil empty pair represents valid empty history; unequal lengths return ErrShape first.
	ErrNilInput = errors.New("fvg: nil input")

	// ErrShape identifies unequal price slice lengths, including a nil/nonempty mismatch.
	// This is a structural failure, not a missing observation or a price-domain error.
	ErrShape = errors.New("fvg: unequal lengths")

	// ErrInvalidOption identifies a nonfinite or negative absolute minimum width.
	// It precedes slice validation; both signs of zero are valid thresholds.
	ErrInvalidOption = errors.New("fvg: invalid minimum width")

	// ErrNonFinite identifies NaN or either infinity in any input price.
	// The indexed diagnostic wraps this sentinel; it outranks ErrBar across the entire history.
	ErrNonFinite = errors.New("fvg: nonfinite price")

	// ErrBar identifies a low strictly greater than its corresponding high.
	// Finite negative prices and equal high/low pairs are legal; this sentinel denotes only geometry.
	ErrBar = errors.New("fvg: invalid bar geometry")
)
