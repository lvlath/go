// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk defines sentinel error categories for admission.
// This file also identifies defensive internal invariant failures.
package tailrisk

import "errors"

var (
	// ErrNilContext identifies an absent context interface.
	// It precedes every other admission failure, even for an empty input.
	// Classify through errors.Is; Compute wraps the sentinel with its stage.
	ErrNilContext = errors.New("tailrisk: nil context")
	// ErrLevel identifies a confidence fraction outside the open unit interval.
	// Zero numerator, zero denominator, equality and levels above one are invalid.
	// This category is evaluated only after the context has been admitted.
	ErrLevel = errors.New("tailrisk: invalid confidence level")
	// ErrSize identifies an unrepresentable combined work-array payload.
	// It is checked before allocating either array, after validating the level.
	// It does not indicate insufficient physical memory or an external quota.
	ErrSize = errors.New("tailrisk: size overflow")
	// errInvariant identifies an impossible internal arithmetic witness failure.
	// It denotes a failure of an exact internal rank, mass or convexity witness.
	// It is not a caller input-domain restriction; publish no candidate on this path.
	errInvariant = errors.New("tailrisk: internal invariant failure")
)
