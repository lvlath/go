// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn implements exact binary64 geometric predicates.
// No quotient, rounded 1-threshold, epsilon or unbounded integer is used.
package doubleturn

import (
	"math"
	"math/bits"

	"github.com/lvlath/go/timeseries/pivots"
)

// A binary64 positive value is m*2^e, with 1<=m<2^53 and -1074<=e<=971.
// Products of two such values have minimum exponent -2148. The sum of a
// positive finite value and a product with a factor <1 is <2^1025.
// 50 words span 3200 bits, covering all positions [0,3172] with headroom.
const (
	binaryBase        = -2148                           // Smallest possible product exponent.
	wideWords         = 50                              // Covers the largest possible sum plus carry headroom.
	fractionBits      = 52                              // Explicit fraction width in IEEE-754 binary64.
	fractionMask      = (uint64(1) << fractionBits) - 1 // Stored fraction, excluding the implicit normal bit.
	exponentMask      = uint64(0x7ff) << fractionBits   // Encoded exponent field, excluding sign.
	significandBits   = fractionBits + 1                // Normal integer significand width.
	subnormalExponent = -1074                           // Exact unit of the subnormal grid.
)

// wide represents a nonnegative integer on the common 2^binaryBase grid.
// All admitted terms and their sums fit in the fixed little-endian word array.
type wide [wideWords]uint64

// decompose extracts the exact integer significand and binary exponent of an admitted binary64.
// It preserves subnormals and zero without a rounded arithmetic reconstruction.
//
// Implementation:
//   - Stage 1: Extract the fraction and exponent-field mask from the IEEE-754 encoding.
//   - Stage 2: Return the explicit fraction at exponent -1074 for zero or subnormals.
//   - Stage 3: For normals, restore the implicit leading bit and obtain the integer exponent from math.Frexp.
//
// Behavior highlights:
//   - x=m*2^e exactly; 0<=m<2^53 and -1074<=e<=971.
//   - No unsigned-to-signed narrowing, float-to-integer rounding or heap allocation.
//
// Inputs:
//   - x: finite nonnegative binary64; threshold zero is permitted.
//
// Returns:
//   - m and e such that the original value equals m times 2^e over the reals.
//
// Determinism:
//   - Bit extraction and Frexp are independent of the price scale and call order.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Callers admit finite positive prices and finite nonnegative thresholds.
//
// AI-Hints:
//   - Do not use the normal implicit bit for subnormals or divide by a rounded power of two.
func decompose(x float64) (uint64, int) {
	b := math.Float64bits(x)
	m := b & fractionMask
	// A zero exponent field denotes zero or a subnormal: no implicit leading bit.
	if b&exponentMask == 0 {
		return m, subnormalExponent
	}
	// Frexp supplies an int exponent directly, avoiding a narrowing integer cast.
	// Its normalized significand is in [1/2,1), so scale by 2^53 to obtain m.
	_, exponent := math.Frexp(x)
	return m | (uint64(1) << fractionBits), exponent - significandBits
}

// addWord adds a shifted unsigned machine word to the fixed exact accumulator.
// It carries all significant bits into adjacent words without rounding or modulo loss.
//
// Implementation:
//   - Stage 1: Split the shift into a word offset and an intra-word offset.
//   - Stage 2: Add the low and high portions using bits.Add64, preserving the carry.
//   - Stage 3: Propagate any remaining carry through the more significant words.
//
// Behavior highlights:
//   - The bound for the admitted hi and lo+threshold*hi is below 2^1025 on the common grid.
//
// Inputs:
//   - w: private fixed-width accumulator; word: unsigned term; shift: nonnegative bit offset.
//
// Returns:
//   - Updates w exactly by word*2^shift.
//
// Determinism:
//   - Little-endian word order and exact unsigned carry propagation.
//
// Complexity:
//   - Time O(wideWords) worst case, Space O(1); wideWords is fixed for binary64.
//
// Notes:
//   - All terms are nonnegative; no intermediate can exceed the proved final sum bound.
//   - Even the most significant shifted term has room for both adjacent words.
//
// AI-Hints:
//   - Do not drop the carry after the second word or shorten the array without proving the exponent range.
func (w *wide) addWord(word uint64, shift int) {
	// Split the shifted term across adjacent little-endian words.
	i, r := shift/64, shift%64
	low, high := word<<r, word>>(64-r)
	var carry uint64
	w[i], carry = bits.Add64(w[i], low, 0)
	i++
	w[i], carry = bits.Add64(w[i], high, carry)
	// Continue until the carry vanishes; the admitted sum cannot exceed wideWords.
	for carry != 0 {
		i++
		w[i], carry = bits.Add64(w[i], 0, carry)
	}
}

// compareGap compares the exact difference hi-lo with the exact product threshold*hi.
// Its sign decides symmetry and depth at inclusive boundaries over real binary64 values.
//
// Implementation:
//   - Stage 1: Use an exact difference in the Sterbenz region and certify a nonzero fused multiply-add sign.
//   - Stage 2: For inconclusive zero or distant operands, decompose each binary64 and multiply the integer significands.
//   - Stage 3: Align both sides on the common 2^binaryBase grid and compare from the most significant word.
//
// Behavior highlights:
//   - No rounded division, rounded 1-threshold, epsilon or overflowed floating product.
//   - A zero FMA is not evidence of exact equality: underflow can erase the sign.
//
// Inputs:
//   - 0 < lo <= hi, both finite; threshold is finite in [0,1).
//
// Returns:
//   - -1, 0, or 1 for the exact ordering of hi-lo versus threshold*hi.
//
// Determinism:
//   - Same exact sign on the certified path and full integer fallback.
//
// Complexity:
//   - Time O(1), Space O(1) for the fixed binary64 domain; fallback scans at most wideWords.
//
// Notes:
//   - The normal-value exponent bounds and the subnormal grid prove representability.
//   - The fixed accumulators stay on the stack; callers never allocate by a price exponent.
//
// AI-Hints:
//   - Do not replace FMA with separate rounded multiplication and subtraction.
//   - Do not treat a rounded zero as an exact equality; retain the fallback.
func compareGap(hi, lo, threshold float64) int {
	// Sterbenz makes hi-lo exact in the factor-of-two region. If hi/2
	// rounds in the subnormal region, both operands are on the same minimum
	// subnormal grid and their difference is still exactly representable.
	if lo >= hi/2 {
		d := math.FMA(-hi, threshold, hi-lo)
		if d < 0 {
			return -1
		}
		if d > 0 {
			return 1
		}
	}
	// A rounded zero is inconclusive; widely separated operands also need exact arithmetic.
	hm, he := decompose(hi)
	lm, le := decompose(lo)
	tm, te := decompose(threshold)
	// Multiply the two at-most-53-bit mantissas without losing any product bits.
	upper, lower := bits.Mul64(hm, tm)
	// Align hi and lo+threshold*hi on the common integer grid.
	var lhs, rhs wide
	lhs.addWord(hm, he-binaryBase)
	rhs.addWord(lm, le-binaryBase)
	rhs.addWord(lower, he+te-binaryBase)
	rhs.addWord(upper, he+te-binaryBase+64)
	// Compare from the most significant word; equality requires all words to match.
	for i := wideWords - 1; i >= 0; i-- {
		if lhs[i] < rhs[i] {
			return -1
		}
		if lhs[i] > rhs[i] {
			return 1
		}
	}
	return 0
}

// geometry classifies one already-admitted chronological FIFO triple.
// The two reversal forms share one exact symmetry predicate and one orientation-specific depth predicate.
//
// Implementation:
//   - Stage 1: Check the inclusive elapsed-index separation before doing numeric work.
//   - Stage 2: Order the endpoint prices and select the strict Peak/Trough pattern.
//   - Stage 3: Apply exact inclusive symmetry and depth comparisons; return absence when any gate fails.
//
// Behavior highlights:
//   - Top depth uses min(A,C) as denominator; Bottom depth uses B.Value.
//   - Repeated kinds stay in FIFO but cannot qualify as alternating geometry.
//
// Inputs:
//   - a, b, c: strictly ordered positive finite pivots in one segment; o: admitted options.
//
// Returns:
//   - Top, Bottom, or zero for a nonqualifying triple; no mutation.
//
// Determinism:
//   - Exact type and price comparisons, no alternate pivot selection.
//
// Complexity:
//   - Time O(1), Space O(1) for binary64.
//
// Notes:
//   - Callers establish nonnegative chronological indices before subtracting them.
//
// AI-Hints:
//   - Never use a percentage difference with a different denominator for Bottom symmetry.
//   - Do not compute (1-MinDepth)*price using rounded intermediates.
func geometry(a, b, c pivots.Event, o Options) Kind {
	// Measure distance in the original observation grid, not confirmation count.
	separation := c.Index - a.Index
	if separation < o.MinSeparation || separation > o.MaxSeparation {
		return 0
	}
	// Use ordered endpoints for the shared symmetry predicate.
	hi, lo := max(a.Value, c.Value), min(a.Value, c.Value)
	if a.Kind == pivots.Peak && b.Kind == pivots.Trough && c.Kind == pivots.Peak {
		// Reject an incorrectly oriented neck before calling compareGap.
		if b.Value < lo && compareGap(hi, lo, o.Tolerance) <= 0 && compareGap(lo, b.Value, o.MinDepth) >= 0 {
			return Top
		}
	} else if a.Kind == pivots.Trough && b.Kind == pivots.Peak && c.Kind == pivots.Trough {
		// Bottoms use the neckline itself as the relative-depth denominator.
		if hi < b.Value && compareGap(hi, lo, o.Tolerance) <= 0 && compareGap(b.Value, hi, o.MinDepth) >= 0 {
			return Bottom
		}
	}
	return 0
}
