// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal defines the sentinel-first failure protocol.
// This file owns error identities and indexed diagnostics that never disclose row payloads.
package conformal

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a missing context interface at Fit or Apply entry.
	// It precedes all other checks; use errors.Is rather than matching its text.
	ErrNilContext = errors.New("conformal: nil context")

	// ErrPlan identifies an invalid exact error fraction or row limit, before input access.
	// Plan.Rank also uses it for a negative count, which cannot be a slice length.
	ErrPlan = errors.New("conformal: invalid plan")

	// ErrBudget identifies a row-count or representable-payload admission failure.
	// Fit and Apply check this before scanning data; it is not a guarantee against runtime OOM.
	ErrBudget = errors.New("conformal: size limit")

	// ErrEmpty identifies a zero calibration count after successful plan validation.
	// It does not apply to an empty Apply batch or an unavailable nonempty calibration.
	ErrEmpty = errors.New("conformal: no calibration rows")

	// ErrBounds identifies a non-finite endpoint or an inverted closed interval.
	// It carries the first offending row index and precedes target validation in that row.
	ErrBounds = errors.New("conformal: invalid bounds")

	// ErrValue identifies a non-finite calibration target in an otherwise valid row.
	// It is a data validation error, not a numerical residual overflow or a missing-label policy.
	ErrValue = errors.New("conformal: non-finite target")

	// ErrNumeric identifies a non-finite TwoSum intermediate or unrepresentable directed result.
	// It is only evaluated after complete input validation and never means Finite=false.
	ErrNumeric = errors.New("conformal: arithmetic range")

	// ErrModel identifies an unusable Calibration value at Apply admission.
	// The zero model is invalid; a successfully fitted unavailable model is valid.
	ErrModel = errors.New("conformal: invalid calibration")
)

// rowError wraps the originating sentinel with the zero-based source row index.
// It preserves errors.Is classification and exposes no forecast, target, or residual values.
// Implementation: format the admitted original index and wrap the sentinel with %w.
// Inputs: i, original row index; err, non-nil package-owned failure class.
// Returns: an error wrapping err, without any caller-supplied numerical data.
// Determinism: fixed format and original source index, independent of score ordering.
// Complexity: Time and Space O(1) for a machine integer and fixed sentinel text.
// Notes: only the error path formats and allocates diagnostic text.
// AI-Hints: classify via errors.Is; never replace %w with %v or expose target values.
func rowError(i int, err error) error {
	return fmt.Errorf("row %d: %w", i, err)
}
