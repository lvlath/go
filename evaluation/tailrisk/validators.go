// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk validates context, confidence and combined workspace size.
// This file reduces equivalent levels before any kernel allocation.
package tailrisk

import "context"

// admit validates the request and returns the canonical confidence fraction.
// Its check order is caller-visible; an earlier failure must not be replaced by a later one.
//
// Implementation:
//   - Stage 1: reject nil context and observe any existing context error.
//   - Stage 2: reject confidence outside the open unit interval and check combined payload size.
//   - Stage 3: reduce the fraction using Euclid's remainder algorithm.
//
// Behavior highlights:
//   - Denominator zero is rejected by numerator >= denominator for all uint32 numerators.
//
// Inputs:
//   - ctx: context interface; no method is invoked before checking nil.
//   - level: raw confidence fraction.
//   - n: nonnegative slice length, or a synthetic nonnegative count in test admission.
//
// Returns:
//   - Canonical Level on success; Level{} on every error.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrLevel, ErrSize in this exact order.
//
// Determinism:
//   - Fixed validation sequence and exact integer remainders.
//
// Complexity:
//   - Time O(log b), Space O(1); no kernel allocation.
//
// Notes:
//   - Size represents both arrays; caller memory quotas are external.
//
// AI-Hints:
//   - Do not move cancellation or size checks ahead of their declared precedence. Never divide by a before validating the fraction.
func admit(ctx context.Context, level Level, n int) (Level, error) {
	// Stage 1: protect the context method call and preserve pre-existing cancellation.
	if ctx == nil {
		return Level{}, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return Level{}, err
	}
	// Stage 2: unsigned numerator >= denominator also catches denominator zero.
	if level.Numerator == 0 || level.Numerator >= level.Denominator {
		return Level{}, ErrLevel
	}
	if err := checkSize(n); err != nil {
		return Level{}, err // Do not allocate either buffer after failed admission.
	}
	// Stage 3: preserve the original pair while Euclid reduces a local copy.
	a, b := level.Numerator, level.Denominator
	for b != 0 {
		a, b = b, a%b // The nonzero divisor makes every remainder safe.
	}
	return Level{Numerator: level.Numerator / a, Denominator: level.Denominator / a}, nil
}

// checkSize admits the combined useful bytes of both private arrays.
// It avoids multiplying a count whose byte representation might overflow native int.
//
// Implementation:
//   - Stage 1: compare the admitted nonnegative count with maxInt/workBytes.
//
// Behavior highlights:
//   - The limit is architecture-dependent; equality is valid.
//
// Inputs:
//   - n: nonnegative native slice length.
//
// Returns:
//   - nil when both buffers fit the representable payload range.
//
// Errors:
//   - ErrSize when n exceeds the divided limit.
//
// Determinism:
//   - One exact integer comparison.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This is not a physical-memory reservation or a recoverable OOM guarantee.
//
// AI-Hints:
//   - Do not replace this division guard with n*workBytes or check the arrays separately.
func checkSize(n int) error {
	if n > maxInt/workBytes {
		return ErrSize // Reject before the unchecked product could overflow.
	}
	return nil // Both useful payloads are representable together.
}
