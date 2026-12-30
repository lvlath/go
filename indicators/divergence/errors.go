// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence classifies admission, ordering and arithmetic failures.
// This file is the single source of sentinel identities for the public operation.
package divergence

import "errors"

var (
	// ErrNilContext identifies a missing context at the entry boundary.
	// It takes precedence over configuration and data errors; no result is published.
	ErrNilContext = errors.New("divergence: nil context")

	// ErrOptions identifies an invalid explicit matching policy.
	// Negative lag, nonpositive span or budget, and negative or nonfinite thresholds are inadmissible.
	ErrOptions = errors.New("divergence: invalid parameters")

	// ErrEvent identifies an individually invalid confirmed extremum or availability coordinate.
	// A row is checked for valid kind, finite value and 0 <= Index < KnownAt <= AvailableAt before order.
	ErrEvent = errors.New("divergence: invalid pivot")

	// ErrOrder identifies a failure of the monotonic stream contract.
	// Individually valid rows must have increasing Index and KnownAt and nondecreasing AvailableAt.
	ErrOrder = errors.New("divergence: ordering violation")

	// ErrBudget identifies an excessive combined input count or unrepresentable output payload.
	// Admission precedes all input scans and result allocations; it is not a physical RAM guarantee.
	ErrBudget = errors.New("divergence: input limit")

	// ErrRange identifies a nonfinite difference during an otherwise eligible comparison.
	// Both amplitude differences must be finite even if one would fail its strict threshold.
	ErrRange = errors.New("divergence: arithmetic range")
)
