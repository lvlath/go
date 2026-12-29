// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic defines stable error classifications for calibration and prediction.
// Classify through errors.Is, not the diagnostic text of a wrapped row failure.
package isotonic

import "errors"

var (
	// ErrNilContext indicates a missing context at Fit admission.
	// This takes precedence over size and row errors; supply an active context.
	ErrNilContext = errors.New("isotonic: nil context")
	// ErrEmpty indicates no training records.
	// A fit must contain at least one admitted observation; prediction has a separate nil-result error.
	ErrEmpty = errors.New("isotonic: empty data")
	// ErrResource indicates an exceeded row, byte or aggregate weight budget.
	// The failure can occur before allocation or at the first row exceeding the remaining aggregate weight.
	ErrResource = errors.New("isotonic: resource limit")
	// ErrNaNInf indicates a nonfinite score.
	// All finite scores, including negative and subnormal values, remain admissible.
	ErrNaNInf = errors.New("isotonic: nonfinite score")
	// ErrLabel indicates a nonbinary label.
	// Only zero and one are allowed; unavailable outcomes are not negative labels.
	ErrLabel = errors.New("isotonic: invalid label")
	// ErrWeight indicates an invalid individual multiplicity.
	// Individual Count must lie in [1,2^53]; exceeding the aggregate budget is ErrResource.
	ErrWeight = errors.New("isotonic: invalid count")
	// ErrPolicy indicates an unknown interpolation or boundary policy.
	// Both enumerations must be explicit even when the score is on a plateau.
	ErrPolicy = errors.New("isotonic: invalid prediction policy")
	// ErrOutOfRange indicates a rejected score outside the fitted domain.
	// Only Reject produces this error; Clamp preserves the endpoint and Outside flag.
	ErrOutOfRange = errors.New("isotonic: outside fitted range")
	// ErrNilResult indicates an absent or uninitialized model.
	// Both nil and non-nil zero FitResult values reject Blocks and Predict.
	ErrNilResult = errors.New("isotonic: uninitialized result")
	// ErrInvariant indicates inconsistent internal block state.
	// The private pipeline failed a consistency check; never publish a partial result or treat it as a caller row error.
	ErrInvariant = errors.New("isotonic: inconsistent block totals")
)
