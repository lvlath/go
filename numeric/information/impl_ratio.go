// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information preserves exact normalized-share ordering and difference.
// This file implements the bounded two-word integer cross-product ratio.
package information

import (
	"math"
	"math/bits"
)

// ratio computes |a*B-b*A|/(a*B+b*A) and the exact order of the two shares.
// The common denominator A*B cancels algebraically before any floating conversion.
// Implementation:
//   - Stage 1: multiply counts and opposite totals into two 64-bit words each.
//   - Stage 2: compare lexicographically, then add and subtract with carry/borrow.
//   - Stage 3: preserve exact zero or convert both wide integers in fixed order.
//
// Behavior highlights: each product/difference fits 107 bits; sum fits 108 bits.
// Inputs: 0 < a <= A <= MaxTotal and 0 < b <= B <= MaxTotal, already admitted.
// Returns: d in [0,1] (rounded), and whether the left exact share is larger.
// Errors: none under admitted invariants; numerical publication belongs to reduce.
// Determinism: larger exact product first, independent of argument order.
// Complexity: Time O(1), Space O(1); fixed two-word operations, no allocations.
// Notes:
//   - A positive ratio cannot underflow: diff >= 1 and sum <= 2^107.
//   - The fixed two-word conversion is not a promise of correctly rounded rational
//     division or exact branch classification for ratios within rounding of the seam.
//   - Each integer limb operation precedes any binary64 rounding.
//
// AI-Hints: never convert the products to float64 before subtraction, and never
// use 64-bit multiplication alone. A difference of one may be significant.
func ratio(a, b, A, B uint64) (d float64, leftGreater bool) {
	// Stage 1: exact 128-bit products preserve all 107 potentially significant bits.
	ah, al := bits.Mul64(a, B) // Numerator of the left share on the common denominator.
	bh, bl := bits.Mul64(b, A) // Same denominator, so exact products define ordering.

	// Unsigned lexicographic ordering of limbs is exact, even when shares round equal.
	leftGreater = ah > bh || (ah == bh && al > bl)
	if !leftGreater {
		ah, bh = bh, ah // Put the larger high word first (equality is harmless).
		al, bl = bl, al // Swap the corresponding low word, preserving the product.
	}

	// Stage 2: low-word carry enters the high word; the total is at most 2^107.
	sl, carry := bits.Add64(al, bl, 0)
	sh, _ := bits.Add64(ah, bh, carry) // A carry out of 128 bits is impossible.
	// Subtract in descending exact order, propagating the low-word borrow.
	dl, borrow := bits.Sub64(al, bl, 0)
	dh, _ := bits.Sub64(ah, bh, borrow) // A final borrow is impossible by ordering.
	if dh == 0 && dl == 0 {
		return 0, leftGreater // Exact proportional equality, never an epsilon test.
	}

	// Stage 3: round each completed nonnegative integer in the prescribed order.
	diff := math.Ldexp(float64(dh), wordBits) + float64(dl)
	sum := math.Ldexp(float64(sh), wordBits) + float64(sl)
	return diff / sum, leftGreater // sum > 0; d may round to one, not to zero.
}
