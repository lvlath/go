// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File errors.go owns stable error identities for CVD admission and arithmetic.
// Classify failures with errors.Is; error text is diagnostic, not a protocol.

package cvd

import "errors"

var (
	// ErrNilContext indicates that no context interface was supplied.
	// It precedes all option and input checks.
	ErrNilContext = errors.New("cvd: nil context")
	// ErrShape indicates unequal trade and reset lengths.
	// Shape is checked after options and before the initial anchor; no result is published.
	ErrShape = errors.New("cvd: shape mismatch")
	// ErrAnchor indicates a missing initial reset in a nonempty batch.
	// The batch cannot establish its initial cumulative state; do not synthesize a reset.
	ErrAnchor = errors.New("cvd: missing initial anchor")
	// ErrSide indicates an unsupported or policy-rejected side.
	// RejectUnknown rejects even zero-volume unknown records; unsupported codes
	// are rejected under both policies. The first failing record index is wrapped.
	ErrSide = errors.New("cvd: invalid side")
	// ErrInvalidOption indicates an unsupported classification method or policy.
	// Method is checked before UnknownPolicy, even for empty batches.
	ErrInvalidOption = errors.New("cvd: invalid option")
	// ErrOverflow indicates an unrepresentable delta, prefix, or output size.
	// The signed delta, signed prefix and unsigned unknown prefix are checked independently.
	// A later compensating record cannot repair an invalid prefix; the result is nil.
	ErrOverflow = errors.New("cvd: overflow")
)
