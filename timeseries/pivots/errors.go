// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines sentinel identities for admission and continuation failures.
// This file separates failure classes from successful warm-up and empty event ledgers.
package pivots

import "errors"

var (
	// ErrNilContext reports a missing batch context interface.
	// It precedes option, shape and numeric validation; no input is read.
	ErrNilContext = errors.New("pivots: nil context")

	// ErrOption reports a nonpositive shoulder or an unrepresentable full width.
	// New and all batch facades reject it before allocating window storage.
	ErrOption = errors.New("pivots: invalid options")

	// ErrShape reports a non-nil mask with a length different from the input series.
	// A nil mask alone means all observations are valid; a non-nil empty mask is not nil.
	ErrShape = errors.New("pivots: mask length mismatch")

	// ErrNonFinite reports NaN or either infinity at a valid observation.
	// Batch validation covers the full series; a rejected Push consumes no index.
	ErrNonFinite = errors.New("pivots: non-finite valid observation")

	// ErrRange reports an exhausted observation counter or unrepresentable allocation payload.
	// It is not a physical-memory budget or a recoverable runtime out-of-memory signal.
	// Failed Push/Restore preserves committed state; a failed batch publishes no result.
	ErrRange = errors.New("pivots: range exceeded")

	// ErrState reports an incompatible snapshot or a nil/uninitialized stream receiver.
	// Snapshot admission checks version, options, Next, tail length and finite values.
	// Rejected restoration never replaces the receiver's continuation.
	ErrState = errors.New("pivots: invalid stream state")

	// ErrInput is a compatibility alias of ErrNilContext, not a separate error category.
	// Prefer ErrNilContext in new callers; errors.Is supports either name.
	ErrInput = ErrNilContext

	// ErrValue is a compatibility alias of ErrNonFinite, not a generic range error.
	// Prefer ErrNonFinite when classifying a rejected valid observation.
	ErrValue = ErrNonFinite

	// ErrLength is a compatibility alias of ErrShape, not a warm-up error.
	// Prefer ErrShape when classifying mismatched series and mask lengths.
	ErrLength = ErrShape
)
