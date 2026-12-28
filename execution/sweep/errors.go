// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep classifies admission, snapshot and result-access failures.
// This file owns sentinel identity and preserves lower-level causes.
package sweep

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext reports an absent context before any snapshot access.
	// A context must be supplied explicitly; cancellation retains its own error.
	ErrNilContext = errors.New("sweep: nil context")
	// ErrSnapshot classifies snapshot access failures while retaining their cause.
	// errors.Is also matches the originating orderbook sentinel.
	ErrSnapshot = errors.New("sweep: invalid snapshot")
	// ErrSide reports an unsupported execution direction.
	// It precedes all other request-field failures.
	ErrSide = errors.New("sweep: invalid side")
	// ErrQuantity reports a zero requested lot count.
	// A budget never substitutes for the mandatory quantity field.
	ErrQuantity = errors.New("sweep: zero request")
	// ErrParticipation reports a rate outside [1, FullBPS].
	// Zero does not select a default participation rate.
	ErrParticipation = errors.New("sweep: invalid participation")
	// ErrLimit reports inconsistent price-limit fields.
	// The bound must be positive when enabled, zero otherwise.
	ErrLimit = errors.New("sweep: invalid price limit")
	// ErrBudget reports inconsistent budget fields or a sell budget.
	// An enabled zero purchase budget is valid and does not cause this error.
	ErrBudget = errors.New("sweep: invalid budget")
	// ErrResource reports an unrepresentable witness or internal range failure.
	// Valid immutable snapshots bound the output; runtime OOM is not this error.
	ErrResource = errors.New("sweep: unrepresentable output")
	// ErrNilResult reports a nil result receiver on Part access.
	// It takes precedence over an invalid position.
	ErrNilResult = errors.New("sweep: nil result")
	// ErrIndex reports an invalid position in Parts of a non-nil result.
	// A zero-value result has no accessible positions.
	ErrIndex = errors.New("sweep: part out of range")
)

// snapshotError preserves both the boundary and underlying sentinel.
// It is used only after a failed accessor, never for ordinary missing volume.
// Implementation: multi-wrap the existing cause with the package category.
// Complexity: O(1) in book length; formatting allocates only on failure.
// AI-Hints: classify both layers with errors.Is, not the diagnostic string.
func snapshotError(err error) error {
	return fmt.Errorf("%w: %w", ErrSnapshot, err)
}
