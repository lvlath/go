// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines the correctly rounded scalar normalization and recurrence.
// This file admits inexpensive arithmetic only when its exact-intermediate proof holds.
package cusum

import "math"

// exactSum tests whether one binary64 addition of finite operands is exact.
// FastTwoSum recovers the rounding residual without allocating a wide integer.
//
// Implementation:
//   - Stage 1: Order operands by absolute magnitude to satisfy FastTwoSum's precondition.
//   - Stage 2: Round the sum and recover its exact residual when the sum is finite.
//   - Stage 3: Certify the sum only if the residual is exactly zero.
//
// Behavior highlights:
//   - Explicit float64 conversions mark the rounding boundaries.
//   - Gradual underflow is safe because finite inputs are integer multiples of 2^-1074.
//
// Inputs: finite a and b; signs and subnormal values are unrestricted.
// Returns: the rounded sum and an exactness flag; an infinite sum is never certified.
// Complexity: Time O(1), Space O(1).
// AI-Hints: Do not use an epsilon comparison or certify a finite sum merely because it did not overflow.
func exactSum(a, b float64) (float64, bool) {
	if math.Abs(a) < math.Abs(b) {
		a, b = b, a // FastTwoSum requires |a| >= |b|, even for opposite signs.
	}
	s := float64(a + b)                                 // The first rounding is deliberate and must not be fused away.
	return s, finite(s) && float64(b-float64(s-a)) == 0 // A nonzero residual requires exact fallback.
}

// normalize rounds the exact quotient (x-Center)/Scale once to binary64.
// It avoids both intermediate subtraction overflow and double rounding of a finite difference.
//
// Implementation:
//   - Stage 1: Use the zero-center or identity-scale path when no extra rounding can occur.
//   - Stage 2: Otherwise certify an exact subtraction using FastTwoSum.
//   - Stage 3: For an inexact or overflowing subtraction, divide the exact integer magnitude,
//     round once using quotient and remainder, restore the sign, and canonicalize zero.
//
// Inputs: finite x and admitted Options with strictly positive finite Scale.
// Returns: rounded signed z, possibly infinite; step classifies that case as ErrRange.
// Determinism: nearest-even rounding at the complete quotient boundary.
// Complexity: Time O(1), Space O(1) for the fixed binary64 representation; no heap workspace.
// AI-Hints: Dividing x and Center separately and subtracting the rounded quotients is not equivalent.
func normalize(x float64, o Options) float64 {
	if o.Center == 0 {
		return canonicalZero(x / o.Scale) // One division directly rounds the exact quotient.
	}
	if o.Scale == 1 {
		return canonicalZero(x - o.Center) // One subtraction is the complete expression.
	}
	if d, exact := exactSum(x, -o.Center); exact {
		return canonicalZero(d / o.Scale) // No rounding error was introduced in the numerator.
	}
	mag, neg := exactMagnitude(x, -o.Center, 0)       // Preserve the exact numerator and sign.
	mant, shift := decompose(o.Scale)                 // Scale = mant * 2^(shift-1074); mant is nonzero.
	q, rem := divideExtended(&mag, mant)              // Retain enough bits and the exact remainder.
	z := roundWide(&q, -shift-divisionBits, rem != 0) // Cancel the common grid exponent.
	if neg {
		z = -z // Round-to-nearest-even is symmetric under sign reversal.
	}
	return canonicalZero(z) // Underflow to zero is valid; only infinity is rejected by step.
}

// accumulate evaluates max(0, RN64(a+z-k)) with one rounding of the exact expression.
// It keeps intermediate overflow distinct from a genuinely unrepresentable positive candidate.
//
// Implementation:
//   - Stage 1: Use one addition when k is zero, otherwise certify an exact first pair.
//   - Stage 2: If neither pair is exact, accumulate signed integer magnitudes without rounding.
//   - Stage 3: Clip a negative exact result or round the nonnegative magnitude once.
//
// Inputs: finite committed a >= 0, finite rounded z, finite k >= 0.
// Returns: nonnegative binary64 candidate; +Inf indicates range failure to step.
// Determinism: no hidden compensation across rows or threshold epsilon.
// Complexity: Time O(1), Space O(1), bounded by binary64 width; no heap workspace.
// AI-Hints: Never clip positive overflow to h or change the three-term expression into two rounded additions.
func accumulate(a, z, k float64) float64 {
	if k == 0 {
		return clamp(a + z) // Exactly one operation is needed for zero allowance.
	}
	if s, exact := exactSum(a, z); exact {
		return clamp(s - k) // Only the final subtraction rounds.
	}
	if s, exact := exactSum(z, -k); exact {
		return clamp(a + s) // Reassociation is legal only with a certified exact intermediate.
	}
	mag, neg := exactMagnitude(a, z, -k) // Resolve cancellation and wide intermediate sums exactly.
	if neg {
		return 0 // A negative candidate is clipped, even if its magnitude exceeds MaxFloat64.
	}
	return roundWide(&mag, minExponent, false) // Exact dyadic input has no fractional remainder.
}

// clamp projects a rounded signed candidate onto the nonnegative accumulator domain.
// It canonicalizes signed zero and clips negative infinity, but preserves positive infinity for ErrRange.
// Complexity: Time O(1), Space O(1). NaN is not produced by admitted finite arithmetic.
func clamp(x float64) float64 {
	if x <= 0 {
		return 0 // The negative branch cannot contribute to a threshold crossing.
	}
	return x // Preserve positive scores, including overflow for the caller to reject.
}
