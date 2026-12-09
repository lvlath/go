// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino defines stable errors for batch admission and exact output range.
// This file owns error identities; diagnostics may wrap them but must preserve errors.Is.
package sortino

import "errors"

var (
	// ErrNilContext identifies an absent context interface at admission.
	// It precedes options, shape and input checks. Cancellation of a supplied
	// context instead returns its own context error.
	ErrNilContext = errors.New("sortino: nil context")
	// ErrNilInput identifies a nil slice paired with a nonempty slice.
	// Such an error also matches ErrShape through errors.Is. Two zero-length
	// slices (nil or allocated) are valid empty data; a nil target is never broadcast.
	ErrNilInput = errors.New("sortino: missing nonempty input counterpart")
	// ErrShape identifies different return and target lengths, before any pair is read.
	// An allocated empty slice paired with a nonempty slice matches only ErrShape,
	// while a missing nil counterpart additionally matches ErrNilInput.
	ErrShape = errors.New("sortino: input lengths differ")
	// ErrInvalidOption identifies a negative or nonfinite annualization factor.
	// It is checked after context admission but before lengths or observations.
	// Either signed zero and every finite positive factor are accepted.
	ErrInvalidOption = errors.New("sortino: invalid periods per year")
	// ErrNonFinite identifies a NaN or infinity in either input series.
	// The indexed diagnostic identifies the first encountered invalid operand;
	// even batches that would be undefined must pass this check.
	ErrNonFinite = errors.New("sortino: nonfinite observation")
	// ErrOverflow identifies an exact required output outside the finite binary64 range.
	// Wide intermediates and representable underflow to zero are not errors.
	// Both requested scores must be in range; a finite base score is not returned
	// if annualization fails. Classify the error with errors.Is, never its text.
	ErrOverflow = errors.New("sortino: result magnitude exceeds float64 range")
)
