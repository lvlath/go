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
	// It precedes all configuration and row checks.
	ErrNilContext = errors.New("forecastscore: nil context")
	// ErrBins identifies a requested histogram size outside [1, MaxBins].
	// It precedes payload admission and probability validation.
	ErrBins = errors.New("forecastscore: invalid bin count")
	// ErrSize identifies an unrepresentable combined result/work payload.
	// It does not promise recovery from system memory exhaustion.
	ErrSize = errors.New("forecastscore: size overflow")
	// ErrNaNInf identifies a nonfinite available probability.
	// Within a field it takes priority over the finite interval check.
	ErrNaNInf = errors.New("forecastscore: nonfinite probability")
	// ErrProbability identifies a finite available probability outside [0,1].
	// Negative zero is admitted and unavailable values are not checked.
	ErrProbability = errors.New("forecastscore: probability outside unit interval")
)

// fieldError preserves a probability failure while identifying its source row.
// The original sentinel remains discoverable through errors.Is.
// Implementation: format the zero-based row and field name around the cause.
// Inputs: index and field identify the first failing available component.
// Returns: a wrapped error; no result data is retained.
// Complexity: O(1) for bounded-width indices and the fixed field names.
// AI-Hints: classify by errors.Is, not by diagnostic text.
func fieldError(index int, field string, cause error) error {
	return fmt.Errorf("forecastscore: row %d %s: %w", index, field, cause)
}
