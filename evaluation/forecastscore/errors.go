// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore defines stable failure classes for paired scoring.
// This file owns sentinel identity and contextual diagnostics.
package forecastscore

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a missing context interface at entry.
	// It precedes all configuration and row checks; use a usable context even for empty input.
	// Result is zero; use errors.Is, not the error message, to recognize this category.
	ErrNilContext = errors.New("forecastscore: nil context")
	// ErrBins identifies a requested histogram size outside [1, MaxBins].
	// It precedes payload admission and probability validation; no implicit bin default exists.
	// Both endpoints of the admitted interval are inclusive; choose bins explicitly.
	ErrBins = errors.New("forecastscore: invalid bin count")
	// ErrSize identifies an unrepresentable combined result/work payload.
	// It is checked before row inspection or result allocation, not a promise of OOM recovery.
	// A request that fits int may still exceed the available system memory.
	ErrSize = errors.New("forecastscore: size overflow")
	// ErrNaNInf identifies a nonfinite available probability.
	// Within a field it takes priority over the finite interval check; masked values are not tested.
	// The returned error wraps this sentinel with the original row and field name.
	ErrNaNInf = errors.New("forecastscore: nonfinite probability")
	// ErrProbability identifies a finite available probability outside [0,1].
	// Negative zero is admitted; even an unpaired available field must pass the interval check.
	// The diagnostic locates the invalid value, but the value is never clipped or replaced.
	ErrProbability = errors.New("forecastscore: probability outside unit interval")
)

// fieldError preserves a probability failure while identifying its source row.
// The wrapped sentinel is the classification contract; the text is a diagnostic.
//
// What:
//   - Attach the original row index and exact field name to a validation error.
//
// Why:
//   - Let a caller locate bad source evidence without parsing text to identify the error
//     category.
//
// Implementation:
//   - Stage 1: Accept the index and field from the validation pass.
//   - Stage 2: Wrap the cause using %w and attach the coordinates.
//   - Stage 3: Return the resulting error without changing the sentinel identity.
//
// Behavior highlights:
//   - Only the error path formats a message; successful validation performs no diagnostic
//     allocation.
//
// Inputs:
//   - index: nonnegative original row index; field: Model or Baseline; cause: the non-nil
//     probability sentinel.
//
// Returns:
//   - A wrapped error discoverable with errors.Is; no row or slice is retained.
//
// Errors:
//   - Preserves the supplied sentinel; does not introduce a new failure category.
//
// Determinism:
//   - Identical coordinates and sentinel give identical text.
//
// Complexity:
//   - Time O(1), space O(1) for fixed-width indices and fixed field/sentinel strings; error
//     formatting allocates.
//
// Notes:
//   - Called only after the field-specific nonfinite or interval check fails.
//
// AI-Hints:
//   - Use errors.Is for category checks. Do not treat the diagnostic as a stable serialization
//     grammar.
func fieldError(index int, field string, cause error) error {
	// Wrap the cause rather than flattening it to text so errors.Is remains authoritative.
	return fmt.Errorf("forecastscore: row %d %s: %w", index, field, cause)
}
