// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn defines stable failure classes.
// Errors distinguish failed admission from successful absence of an event.
package doubleturn

import "errors"

var (
	// ErrInput identifies an absent batch context interface.
	// It precedes all option, shape and numeric checks; no result is published.
	ErrInput = errors.New("doubleturn: nil context")
	// ErrNilContext is a compatibility name for ErrInput, not another error class.
	// Both names are recognized by errors.Is; never branch on their message text.
	ErrNilContext = ErrInput
	// ErrOption identifies invalid geometry or temporal policy, including pivot shoulders.
	// When the nested constructor rejects its options, pivots.ErrOption is preserved too.
	ErrOption = errors.New("doubleturn: invalid options")
	// ErrShape identifies a supplied non-nil mask whose length differs from the price series.
	// An empty non-nil mask is not equivalent to nil for a nonempty history.
	ErrShape = errors.New("doubleturn: mask length mismatch")
	// ErrPrice identifies a finite unmasked close that is not strictly positive.
	// Both signed zeros and negatives fail; non-finite inputs have higher precedence.
	ErrPrice = errors.New("doubleturn: nonpositive price")
	// ErrNonFinite identifies NaN or either infinity in an unmasked observation.
	// Batch admission checks this class globally before the finite price-domain error.
	ErrNonFinite = errors.New("doubleturn: non-finite price")
	// ErrState identifies an unconfigured stream or incompatible continuation.
	// Restore preserves the receiver on failure and retains a returned nested cause.
	ErrState = errors.New("doubleturn: invalid state")
	// ErrRange identifies an exhausted index or unrepresentable storage payload.
	// Resource admission does not guarantee available physical RAM or recover runtime OOM.
	ErrRange = errors.New("doubleturn: range exceeded")
)
