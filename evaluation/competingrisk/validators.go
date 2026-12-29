// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk admits cohort sizes, input rows and numerical states.
// This file owns fail-fast validation without allocation or probability repair.
package competingrisk

import (
	"context"
	"fmt"
	"math"
)

const (
	// subjectBytes bounds Subject's padded scalar layout on supported 32/64-bit Go ports.
	subjectBytes = 16
	// pointBytes64 bounds Point's padded layout even when int is 64 bits.
	pointBytes64 = 64
)

// validateBudget admits the explicit limit, row count and worst-case payload.
// The architecture's signed int range bounds the conservative combined payload.
// Inputs: n is the subject count; limit is the positive caller budget.
// Returns: nil on admission, ErrBudget otherwise; no allocation or size multiplication.
// Complexity: Time O(1), Space O(1).
// AI-Hints: an admitted payload is not a guarantee of available RAM.
func validateBudget(n, limit int) error {
	// Reject invalid policy and count before performing architecture arithmetic.
	if limit <= 0 || limit > maxSubjects || n < 0 || n > limit {
		return ErrBudget
	}
	// Use the signed native integer maximum and a conservative padded layout.
	maxInt := int(^uint(0) >> 1)
	return validatePayload(n, maxInt)
}

// validatePayload checks the worst-case bytes of a copy and one Point per subject.
// A supplied integer ceiling permits boundary verification without large allocations.
// Inputs: n and maxInt are nonnegative counts and byte capacity respectively.
// Returns: ErrBudget if either is negative or their required payload cannot fit.
// Complexity: Time O(1), Space O(1).
func validatePayload(n, maxInt int) error {
	// Divide first; multiplying an arbitrary n could overflow before a comparison.
	if n < 0 || maxInt < 0 || n > maxInt/(subjectBytes+pointBytes64) {
		return ErrBudget
	}
	return nil
}

// poll checks cancellation at the fixed logical object interval, including index zero.
// It bounds uninterrupted row work without using timers or a shared mutable counter.
// Inputs: usable ctx and a nonnegative absolute row index i.
// Returns: the original context error at a checkpoint, nil otherwise.
// Complexity: Time O(1), Space O(1).
func poll(ctx context.Context, i int) error {
	// A global index also bounds polling across many small groups.
	if i%pollInterval == 0 {
		return ctx.Err()
	}
	return nil
}

// validateRows admits every subject before any private buffer is allocated.
// The first invalid original row wins; time has priority over cause within a row.
// Inputs: usable ctx and a read-only subject slice.
// Returns: nil, a context error, or an indexed error wrapping ErrTime/ErrCause.
// Determinism: ascending original index, independent of eventual sorted order.
// Complexity: Time O(n), Space O(1) on success.
func validateRows(ctx context.Context, rows []Subject) error {
	for i, r := range rows {
		// Cancellation at a checkpoint wins over validation of the following row.
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Duration zero is valid; only a negative coordinate violates the grid domain.
		if r.Duration < 0 {
			return fmt.Errorf("row %d: %w", i, ErrTime)
		}
		// The three stable cause codes are contiguous and exclude zero.
		if r.Cause < First || r.Cause > Censor {
			return fmt.Errorf("row %d: %w", i, ErrCause)
		}
	}
	return nil
}

// validProbability admits a finite nonnegative arithmetic quantity.
// Conservation, rather than per-field clipping, bounds published probabilities.
// Complexity: Time O(1), Space O(1).
func validProbability(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) && x >= 0 }

// validateNumeric checks the published state and its group-scaled conservation residual.
// The tolerance measures rounding, not sampling uncertainty or confidence.
// Inputs: post-transition s, f1, f2 and the positive number m of processed groups.
// Returns: ErrNumeric for invalid values, invalid m or excessive absolute residual.
// Determinism: sum in the stated order (s+f1)+f2; never clip or renormalize.
// Complexity: Time O(1), Space O(1).
func validateNumeric(s, f1, f2 float64, m int) error {
	// Finite nonnegative states and a legitimate processed-group count are required.
	if m < 1 || m > maxSubjects || !validProbability(s) || !validProbability(f1) || !validProbability(f2) {
		return ErrNumeric
	}
	// The group bound keeps the float conversion exact; the scale is independent of n.
	if math.Abs((s+f1)+f2-1) > residualFactor*(float64(m)+1)*epsilon {
		return ErrNumeric
	}
	return nil
}
