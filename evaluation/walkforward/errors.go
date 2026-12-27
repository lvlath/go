// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward defines the error categories of chronological admission.
// This file owns the stable sentinels; callers classify wrapped errors with errors.Is.
package walkforward

import "errors"

var (
	// ErrNilContext identifies a nil context interface before any other validation.
	// A non-nil context whose methods cannot be called is outside the supported domain.
	ErrNilContext = errors.New("walkforward: nil context")

	// ErrWindow identifies empty, reversed or overlapping decision intervals.
	// It precedes row-budget checks; touching intervals are legal, and signed times are accepted.
	ErrWindow = errors.New("walkforward: invalid window")

	// ErrLimit identifies a nonpositive MaxRows or an input length above MaxRows.
	// It counts all input rows, including those outside decision periods, before traversing them.
	ErrLimit = errors.New("walkforward: row limit exceeded")

	// ErrSize identifies a result payload whose byte count cannot be represented as int.
	// It is a preallocation arithmetic guard, not a runtime out-of-memory classification.
	ErrSize = errors.New("walkforward: result size not representable")

	// ErrOrder identifies a pair (Issue, Key) not strictly greater than its predecessor.
	// It wins over mask and time defects on the same row; the error carries its original index.
	ErrOrder = errors.New("walkforward: invalid issue or key order")

	// ErrTime identifies HorizonEnd <= Issue or a ready LabelAt <= Issue.
	// Late FeaturesAt and early outcomes relative to HorizonEnd are not malformed times.
	ErrTime = errors.New("walkforward: inconsistent times")

	// ErrMask identifies a nonzero FeaturesAt or LabelAt hidden by its false readiness flag.
	// It precedes time consistency on the same row; a ready zero timestamp is not missing.
	ErrMask = errors.New("walkforward: hidden timestamp")
)
