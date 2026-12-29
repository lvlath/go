// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv exposes sentinel-first errors for exact variation.
// This file owns stable failure classes and original-index diagnostics.
package rv

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext reports a nil context before any option or data access.
	// Use an explicit context even when the caller does not require cancellation.
	ErrNilContext = errors.New("rv: nil context")
	// ErrOptions reports Window<2 or CadenceNS<=0 after context admission.
	// No cadence or window default is inferred from observations.
	ErrOptions = errors.New("rv: invalid cadence or window")
	// ErrNilInput reports an omitted (nil) grid after option admission.
	// An omitted grid is distinguishable from an explicitly empty grid.
	ErrNilInput = errors.New("rv: omitted grid")
	// ErrEmptyInput reports a non-nil grid with no scheduled rows.
	// A nonempty all-gap grid is a successful measurement of missingness.
	ErrEmptyInput = errors.New("rv: empty grid")
	// ErrLimit reports a row count above MaxRows or unrepresentable Point payload.
	// Reduce the batch size rather than silently truncating scheduled coordinates.
	ErrLimit = errors.New("rv: resource limit")
	// ErrGrid reports an invalid endpoint or adjacent delta, even on gaps and resets.
	// The witness names the original row and EndNS; no epoch alignment is inferred.
	ErrGrid = errors.New("rv: inconsistent grid")
	// ErrNonFinite reports a NaN or infinity on an observed row after its grid check.
	// Only Valid=true admits the numeric domain; an invalid payload is ignored.
	ErrNonFinite = errors.New("rv: nonfinite observed return")
	// ErrOverflow reports a ready statistic whose correctly rounded value is infinite.
	// A wide transient warmup sum is not itself an error; only ready publication matters.
	ErrOverflow = errors.New("rv: unrepresentable publication")
	// ErrNilResult reports an At or Last query on a nil VariationResult receiver.
	// IsNil is safe on the same receiver and does not classify an error.
	ErrNilResult = errors.New("rv: nil result")
	// ErrIndex reports a negative index, an index outside Points, or an empty Last query.
	// The current caller-owned Points length is authoritative for the access.
	ErrIndex = errors.New("rv: row out of range")
)

// rowError attaches the zero-based input coordinate and stable field name.
// It preserves errors.Is classification through one wrapped sentinel.
// Implementation:
//   - Format the original coordinate and field into the diagnostic.
//   - Wrap the canonical cause with %w so callers can classify it with errors.Is.
//
// Inputs: original index, named field, canonical cause.
// Returns: a diagnostic error; no mutable state or input is retained.
// Determinism: the input coordinate and field are emitted without reordering.
// Complexity: O(1) bounded formatting work and error storage.
// AI-Hints: use errors.Is for branching; the diagnostic is not a machine protocol.
func rowError(i int, field string, err error) error {
	return fmt.Errorf("rv: row %d field %s: %w", i, field, err)
}
