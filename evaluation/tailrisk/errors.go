// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk defines sentinel error categories for admission.
// This file also identifies defensive internal invariant failures.
package tailrisk

import "errors"

var (
	// ErrNilContext identifies an absent context interface.
	// It precedes every other admission failure.
	ErrNilContext = errors.New("tailrisk: nil context")
	// ErrLevel identifies a confidence fraction outside the open unit interval.
	// Zero numerator or denominator is invalid.
	ErrLevel = errors.New("tailrisk: invalid confidence level")
	// ErrSize identifies an unrepresentable combined work-array payload.
	// It is checked before allocating either array.
	ErrSize = errors.New("tailrisk: size overflow")
	// errInvariant identifies an impossible internal arithmetic witness failure.
	// It is not an input-domain restriction.
	errInvariant = errors.New("tailrisk: internal invariant failure")
)
