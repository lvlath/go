// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor defines admission rules for closed-trade computation.
// This file checks context before any arithmetic; every int64 trade is admissible.
package profitfactor

import "context"

// validateContext enforces context precedence before reading trade data.
// A nil interface is invalid; an admitted context must be usable by its caller.
// Implementation:
//   - Stage 1: reject a nil interface before invoking any methods on it.
//   - Stage 2: return the current context error unchanged, if present.
//
// Behavior highlights:
//   - No shape, sign, length or finite-value validation is required for []int64.
//
// Inputs:
//   - ctx: caller-supplied context; typed-nil custom implementations are unsupported.
//
// Returns:
//   - error: nil if admitted; otherwise the failure before any trade is read.
//
// Errors:
//   - ErrNilContext: nil interface.
//   - ctx.Err(): cancellation or deadline failure, without translation.
//
// Determinism:
//   - Nil interface check precedes the single context observation.
//
// Complexity:
//   - Time O(1), Space O(1), excluding caller-defined context method costs.
//
// Notes:
//   - Admission is not a promise that the context remains active during the scan.
//
// AI-Hints:
//   - Do not substitute context.Background or inspect dynamic pointers using reflection.
//   - Empty data must not bypass admission; the facade owns the final publication check.
func validateContext(ctx context.Context) error {
	// Reject an absent context before calling its methods.
	if ctx == nil {
		return ErrNilContext
	}
	// Preserve the exact cancellation/deadline category exposed by the caller.
	return ctx.Err()
}
