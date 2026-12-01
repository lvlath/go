// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg implements exact threshold decisions on finite binary64 endpoints.
// This file isolates rounding-sensitive arithmetic from the geometric scan.
package fvg

import "math"

// widthAtLeast compares the mathematical difference upper-lower with minimum.
// It avoids materializing a possibly unrepresentable width in the public result.
//
// Implementation:
//   - Stage 1: round the positive difference once to binary64.
//   - Stage 2: if that value differs from minimum, use monotonic rounding to decide.
//   - Stage 3: at equality, recover the exact residual with FastTwoSum and test its sign.
//
// Behavior highlights:
//   - A rounded +Inf exceeds every finite minimum and needs no residual computation.
//   - An exact width below minimum that rounds up to minimum is rejected.
//   - Subnormal operands and cancellation of nearly equal endpoints are supported.
//
// Inputs:
//   - lower, upper: finite binary64 endpoints with upper > lower, already validated.
//   - minimum: validated finite nonnegative absolute threshold.
//
// Returns:
//   - bool: true exactly when the real difference of the supplied binary64 values is >= minimum.
//
// Errors:
//   - None: this private helper relies on validated inputs and strict geometry.
//
// Determinism:
//   - Explicit float64 rounding points and exact sign comparison; no tolerance.
//
// Complexity:
//   - Time O(1), Space O(1), no heap allocation or variable-precision arithmetic.
//
// Notes:
//   - FastTwoSum requires magnitude-ordered operands and a finite rounded sum.
//   - Binary64 round-to-nearest with gradual underflow preserves the residual identity.
//
// AI-Hints:
//   - Do not simplify the equality branch to >= on the rounded difference.
//   - Do not run FastTwoSum for an infinite rounded difference or remove magnitude ordering.
func widthAtLeast(lower, upper, minimum float64) bool {
	// Explicit rounding prevents a compiler from retaining excess precision across the decision.
	d := float64(upper - lower)

	// Since minimum is representable, monotonic rounding settles every unequal case.
	// In particular, +Inf is decisive without computing an infinite residual.
	if d != minimum {
		return d > minimum
	}

	// The subtraction is addition of two exact binary64 operands; negation is exact.
	a, b := upper, -lower

	// FastTwoSum requires |a| >= |b|, including when the larger endpoint is negative.
	if math.Abs(a) < math.Abs(b) {
		a, b = b, a
	}

	// Recover the rounded contribution of b; the explicit conversion fixes binary64 rounding.
	z := float64(d - a)
	// The error-free transformation gives exact a+b = d+residual.
	residual := float64(b - z)

	// Here d equals the threshold: a negative residual is the only reason to reject.
	return residual >= 0
}
