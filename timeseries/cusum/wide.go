// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines the fixed-width exact fallback for binary64 arithmetic.
// This file owns mantissa decomposition, magnitude operations, division, and nearest-even rounding.
package cusum

import (
	"math"
	"math/bits"
)

const (
	// minExponent is the exponent of the least positive binary64 subnormal.
	// Every finite binary64 is an integer multiple of this grid unit.
	minExponent = -1074
	// fractionBits excludes the implicit leading bit of a normal binary64.
	fractionBits = 52
	// precisionBits includes that leading bit and is the maximum retained significand width.
	precisionBits = fractionBits + 1
	// wordBits is the width of each unsigned magnitude limb.
	wordBits = 64
	// divisionBits guarantees at least 54 quotient bits for every nonzero exact numerator:
	// D >= 1 and mant < 2^53 imply floor(D*2^106/mant) >= 2^53.
	divisionBits = 2 * precisionBits
	// wideWords bounds exact signed sums and the extended numerator. Three finite binary64
	// magnitudes require at most 2100 bits; another 106 bits still fit in 35*64 = 2240 bits.
	wideWords = 35
	// fractionMask selects the stored fraction; exponentMask selects the 11-bit biased exponent.
	fractionMask = (uint64(1) << fractionBits) - 1
	exponentMask = 0x7ff
)

// wide stores an unsigned integer in little-endian limb order, independently of CPU byte order.
// The fixed format bounds every admitted intermediate and avoids arbitrary-precision heap objects.
// Complexity: Space O(wideWords), constant for binary64.
type wide [wideWords]uint64

// decompose returns |x| = mant * 2^(shift-1074) for a finite binary64 value.
// Normal numbers restore the implicit leading bit; subnormals use the unshifted integer grid.
//
// Implementation:
//   - Stage 1: Extract the stored fraction and distinguish zero/subnormal encodings.
//   - Stage 2: For normal values, obtain the exact exponent as an int via math.Frexp.
//   - Stage 3: Restore the leading bit and translate the exponent to the integer grid.
//
// Inputs: any finite x; the sign is intentionally ignored.
// Returns: mant <= 2^53-1; shift in [0,2045]. Zero has mant=0, shift=0.
// Determinism: exact integer decomposition of the binary64 bit pattern, no numerical rounding.
// Complexity: Time O(1), Space O(1).
// AI-Hints: Do not narrow an unsigned exponent to int or apply the implicit bit to subnormals.
func decompose(x float64) (mant uint64, shift int) {
	raw := math.Float64bits(x) // Read the portable IEEE 754 encoding, not native byte order.
	mant = raw & fractionMask  // Extract only the stored fraction, excluding sign and exponent.
	if raw&(exponentMask<<fractionBits) == 0 {
		return mant, 0 // Zero/subnormal: no implicit leading bit or exponent shift.
	}
	// Frexp returns the unbiased exponent plus one as an int. For normal finite x,
	// exponent is in [-1021,1024]. Subtract 53 significand bits and the grid exponent.
	_, exponent := math.Frexp(x)
	return mant | (uint64(1) << fractionBits), exponent - minExponent - precisionBits
}

// addFloat adds one finite absolute operand to an exact unsigned grid magnitude.
// The fixed admission bound (at most three finite operands) guarantees carry propagation terminates.
//
// Implementation:
//   - Stage 1: Decompose the value and locate the starting word and bit offset.
//   - Stage 2: Add the low and high parts using bits.Add64 with carry propagation.
//   - Stage 3: Propagate any remaining carry until it clears.
//
// Inputs: w points to an admitted partial magnitude; x is finite, sign ignored.
// Returns: w updated in place, without arithmetic rounding or heap allocation.
// Complexity: Time O(wideWords) worst case, Space O(1) additional words.
// AI-Hints: A carry can escape the two directly written words when a previous operand overlaps them.
func (w *wide) addFloat(x float64) {
	mant, shift := decompose(x)                 // Absolute mantissa and grid shift.
	i, offset := shift/wordBits, shift%wordBits // Split the bit position into limb and intra-limb offset.
	var carry uint64
	w[i], carry = bits.Add64(w[i], mant<<offset, 0) // Lower part may overflow into the next limb.
	i++
	w[i], carry = bits.Add64(w[i], mant>>(wordBits-offset), carry) // A shift by 64 is intentionally zero in Go.
	for carry != 0 {
		i++                                      // The admitted magnitude width leaves room for every carry.
		w[i], carry = bits.Add64(w[i], 0, carry) // Carry through an existing all-ones limb if necessary.
	}
}

// compare orders two unsigned magnitudes from their most significant limbs.
// The first differing limb determines integer order; all equal limbs return zero.
// Inputs: two non-nil fixed-width magnitudes; neither is mutated.
// Returns: -1 for w<v, 0 for equality, 1 for w>v.
// Complexity: Time O(wideWords), Space O(1).
func (w *wide) compare(v *wide) int {
	for i := wideWords - 1; i >= 0; i-- {
		if w[i] < v[i] {
			return -1 // Lower words cannot reverse the ordering.
		}
		if w[i] > v[i] {
			return 1
		}
	}
	return 0 // Exact equality, not a tolerance-based comparison.
}

// subtract replaces w by the exact unsigned difference w-v, requiring w >= v.
// Low-to-high borrow propagation preserves cancellation down to the least subnormal grid unit.
// Inputs: non-nil magnitudes; v is read-only and w owns its storage.
// Complexity: Time O(wideWords), Space O(1). The admitted ordering guarantees final borrow zero.
func (w *wide) subtract(v *wide) {
	var borrow uint64
	for i := range w {
		w[i], borrow = bits.Sub64(w[i], v[i], borrow) // Higher limbs absorb any lower-limb borrow.
	}
}

// exactMagnitude computes the sign and exact grid magnitude of a+b+c.
// It separates signs before addition, avoiding both intermediate overflow and loss by cancellation.
//
// Implementation:
//   - Stage 1: Accumulate positive and negative magnitudes in separate fixed arrays.
//   - Stage 2: Compare the unsigned totals before subtraction.
//   - Stage 3: Subtract smaller from larger and publish the resulting sign and magnitude.
//
// Inputs: three finite binary64 operands (zero is allowed for a missing third term).
// Returns: detached magnitude and negative flag; equality has nonnegative sign.
// Complexity: Time O(wideWords), Space O(wideWords), both fixed for binary64.
// AI-Hints: Do not subtract unsigned limbs before establishing the larger magnitude.
func exactMagnitude(a, b, c float64) (wide, bool) {
	var pos, neg wide // Two bounded integer accumulators represent the signs separately.
	for _, x := range [3]float64{a, b, c} {
		if x < 0 {
			neg.addFloat(x) // addFloat intentionally ignores the sign bit.
		} else {
			pos.addFloat(x) // Signed zero contributes zero to the positive magnitude.
		}
	}
	if pos.compare(&neg) < 0 {
		neg.subtract(&pos) // The negative total is larger, so subtraction cannot underflow.
		return neg, true
	}
	pos.subtract(&neg) // Includes exact cancellation; canonical zero has nonnegative sign.
	return pos, false
}

// divideExtended computes floor(magnitude*2^divisionBits/mant) and the exact remainder.
// Long division preserves the discarded fractional tail needed for correct quotient rounding.
//
// Implementation:
//   - Stage 1: Left-shift the numerator by divisionBits into a separate fixed array.
//   - Stage 2: Divide limbs from most significant to least significant with carried remainder.
//   - Stage 3: Return the integer quotient and final remainder independently.
//
// Inputs: non-nil admitted numerator; 1 <= mant < 2^53 from the positive scale.
// Returns: exact q and rem, with 0 <= rem < mant.
// Complexity: Time O(wideWords), Space O(wideWords), constant for binary64.
// AI-Hints: Do not discard the final remainder or pass a high word >= mant to bits.Div64.
func divideExtended(w *wide, mant uint64) (q wide, rem uint64) {
	const words, offset = divisionBits / wordBits, divisionBits % wordBits
	for i := wideWords - 1; i >= words; i-- {
		q[i] = w[i-words] << offset // Whole-word displacement plus lower part of a cross-word shift.
		if i > words {
			q[i] |= w[i-words-1] >> (wordBits - offset) // Bring in high bits from the previous limb.
		}
	}
	for i := wideWords - 1; i >= 0; i-- {
		q[i], rem = bits.Div64(rem, q[i], mant) // Previous remainder is strictly below the nonzero divisor.
	}
	return q, rem // Original magnitude remains read-only.
}

// bitLen finds the number of significant bits of an unsigned magnitude.
// Leading zero limbs are skipped; zero has bit length zero.
// Complexity: Time O(wideWords), Space O(1).
func (w *wide) bitLen() int {
	for i := wideWords - 1; i >= 0; i-- {
		if w[i] != 0 {
			return i*wordBits + bits.Len64(w[i]) // Count complete lower limbs and the top nonzero limb.
		}
	}
	return 0 // Mathematical zero; admitted fallback paths normally avoid this case.
}

// lowAfterShift retrieves the low word of w shifted right by a nonnegative bit count.
// Only two adjacent limbs are needed; an out-of-width shift is mathematically zero.
// Complexity: Time O(1), Space O(1). The original magnitude is read-only.
func (w *wide) lowAfterShift(shift int) uint64 {
	i, offset := shift/wordBits, shift%wordBits
	if i >= wideWords {
		return 0 // No bits remain above this shift; protect the array boundary.
	}
	v := w[i] >> offset // Retain the lower part of the requested 64-bit word.
	if i+1 < wideWords {
		v |= w[i+1] << (wordBits - offset) // Fill its high part if another limb exists.
	}
	return v
}

// anyBelow reports whether at least one bit strictly below limit is set.
// It supplies the sticky bit for round-to-nearest-even without approximating a remainder.
// Inputs: nonnegative bit limit; w remains read-only.
// Complexity: Time O(wideWords), Space O(1).
func (w *wide) anyBelow(limit int) bool {
	i, offset := limit/wordBits, limit%wordBits
	for j := 0; j < i && j < wideWords; j++ {
		if w[j] != 0 {
			return true // A complete discarded limb already contains a set bit.
		}
	}
	return i < wideWords && w[i]&((uint64(1)<<offset)-1) != 0 // Inspect the remaining partial limb, if any.
}

// roundWide rounds (w + fraction)*2^base to binary64, ties to even.
// A nonzero fractional tail is represented by sticky; its magnitude is strictly below one.
//
// Implementation:
//   - Stage 1: Choose the coarsest necessary grid: at most 53 bits and no finer than 2^-1074.
//   - Stage 2: Extract retained bits and use guard, sticky, and parity for nearest-even rounding.
//   - Stage 3: Scale the exact retained integer into binary64; overflow is represented by +Inf.
//
// Inputs: unsigned magnitude w, exact base exponent, sticky for a nonzero fractional remainder.
// For sticky=true, the nonzero extended quotient has at least 54 bits, ensuring shift>=1.
// Returns: nonnegative finite or infinite rounded value; positive zero on underflow.
// Complexity: Time O(wideWords), Space O(1) additional storage.
// AI-Hints: Do not round a mantissa before selecting the subnormal grid or discard a nonzero division remainder.
func roundWide(w *wide, base int, sticky bool) float64 {
	length := w.bitLen()                                    // Determine the exact integer magnitude before choosing its binary64 grid.
	shift := max(0, length-precisionBits, minExponent-base) // Combine precision and subnormal spacing constraints.
	if shift > length {
		return 0 // Even the highest bit lies strictly below half of the smallest retained unit.
	}
	v := w.lowAfterShift(shift) // Keep no more than 53 significant bits.
	if shift > 0 && w.lowAfterShift(shift-1)&1 != 0 && (sticky || w.anyBelow(shift-1) || v&1 != 0) {
		v++ // Above halfway rounds up; exact halfway rounds to the even retained integer.
	}
	// v <= 2^53, so conversion to float64 is exact. Ldexp cannot double-round:
	// the selected grid is already at least the minimum subnormal spacing.
	return math.Ldexp(float64(v), base+shift)
}
