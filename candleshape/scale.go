// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape computes correctly rounded morphology over the full binary64 domain.
// This file certifies direct differences and implements the exact, bounded integer fallback.
// AI-Hints: do not scale prices in floating point before subtracting; small distances can vanish.
package candleshape

import (
	"math"
	"math/bits"
)

const (
	// wideWords covers the maximum 2099-bit range and the 2100-bit doubled remainder.
	// 33 limbs give 2112 bits; no arbitrary-size allocation is needed for finite binary64 prices.
	wideWords = 33
	// wordBits is the fixed width of a uint64 limb, independent of the machine word size.
	wordBits = 64
	// fractionBits counts stored fraction bits; a normal value has one additional implicit bit.
	fractionBits = 52
	// exponentMask extracts the eleven-bit biased exponent, excluding the sign bit.
	exponentMask = 0x7ff
	// fractionMask isolates the stored fraction, excluding exponent and sign bits.
	fractionMask = (uint64(1) << fractionBits) - 1
	// subnormalExponent is the magnitude of the exponent of the minimum positive binary64.
	// All finite prices are exact integer multiples of 2^-1074.
	subnormalExponent = 1074
	// maxNormalShift is the magnitude of the smallest normal leading-bit exponent (-1022).
	// A ratio normalized with a larger shift has fewer than 52 retainable fraction bits.
	maxNormalShift = 1022
)

// wide represents an unsigned integer in little-endian 64-bit limbs.
// It is used for prices in units of 2^-1074 and for dimensionless quotient remainders.
//
// Behavior highlights:
//   - The zero value is the exact integer zero; all operations have fixed storage.
//   - A finite price magnitude has at most 2098 bits; an ordered difference has at most 2099.
//   - Normalization and remainder doubling need at most 2100 bits, below capacity.
//
// Complexity:
//   - Space O(w), w=33; operations visit at most w limbs unless stated otherwise.
//
// Notes:
//   - Each mutator has a mathematical precondition on capacity or operand order.
//   - The final carry or borrow is discarded only under those proved preconditions.
//
// AI-Hints:
//   - Never reduce capacity using the 53-bit significand alone: exponent gaps are real bits.
type wide [wideWords]uint64

// exactDifference certifies a nonnegative subtraction using the FastTwoSum residual identity.
// Finiteness alone is insufficient: rounded finite differences can corrupt a final quotient.
//
// Implementation:
//   - Stage 1: canonicalize equality to +0 and put the greater magnitude first.
//   - Stage 2: compute the nonnegative rounded difference; reject an infinite intermediate.
//   - Stage 3: use the exact residual identity to certify whether the rounded difference is exact.
//
// Behavior highlights:
//   - For |x| >= |y|, s=RN(x+y), z=RN(s-x), the residual y-z is exact
//     when s is finite (including gradual underflow). Hence z==y iff s is exact.
//   - Negating and swapping endpoints preserves hi-lo and the magnitude precondition.
//
// Inputs:
//   - hi, lo: admitted finite endpoints with hi >= lo.
//
// Returns:
//   - float64: rounded difference, or zero on overflow; bool: exactness certificate.
//   - A false certificate instructs the caller to discard the approximation.
//
// Determinism:
//   - Equality includes signed zeros; all exact zero differences are +0.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// AI-Hints:
//   - Do not use an epsilon in the residual check or merely test for Inf.
func exactDifference(hi, lo float64) (float64, bool) {
	if hi == lo {
		return 0, true // Preserve positive zero even for mixed signed-zero endpoints.
	}
	if math.Abs(hi) < math.Abs(lo) {
		hi, lo = -lo, -hi // Enforce FastTwoSum's magnitude order without changing the difference.
	}
	d := hi - lo // One binary64 subtraction; the exact real range may be wider.
	if math.IsInf(d, 0) {
		return 0, false // The fixed-width fallback handles this admitted price pair.
	}
	return d, d-hi == -lo // Zero residual certifies the difference, not merely its finiteness.
}

// magnitude decodes |x| as an exact unsigned integer multiple of 2^-1074.
// Normal and subnormal numbers share a common grid without any floating-point rescaling.
//
// Implementation:
//   - Stage 1: extract the fraction and raw exponent, ignoring the sign bit.
//   - Stage 2: restore the implicit normal bit and compute the integer shift.
//   - Stage 3: deposit the significand into at most two adjacent limbs.
//
// Inputs:
//   - x: finite binary64; either signed zero maps to integer zero.
//
// Returns:
//   - wide: exact magnitude in the common dyadic unit.
//
// Determinism:
//   - Pure bit decoding; for finite input shift <= 2045 and highest limb <= 32.
//
// Complexity:
//   - Time O(w) for zero initialization, O(1) limb writes; Space O(w).
//
// AI-Hints:
//   - Subnormals have no implicit leading bit; adding one changes the price.
func magnitude(x float64) wide {
	raw := math.Float64bits(x)                       // Read the IEEE encoding without unsafe conversion.
	mantissa := raw & fractionMask                   // Keep only the stored fraction.
	exponent := (raw >> fractionBits) & exponentMask // Remove the sign from the biased exponent.
	var shift uint64                                 // Subnormal and zero fractions are already expressed in the common unit.
	if exponent != 0 {
		mantissa |= uint64(1) << fractionBits // Restore the implicit bit of a normal number.
		shift = exponent - 1                  // E-1023-52+1074 = E-1.
	}
	var out wide                                // Zero all limbs before writing the nonzero significand span.
	i, offset := shift/wordBits, shift%wordBits // Locate the starting limb and intra-limb shift.
	out[i] = mantissa << offset                 // Store the low portion, with any spill handled below.
	if offset != 0 {
		out[i+1] = mantissa >> (wordBits - offset) // Store only the bits crossing the limb boundary.
	}
	return out
}

// add adds v to w exactly under the fixed-width capacity invariant.
// It is used only for opposite-sign price magnitudes, whose sum needs at most 2099 bits.
// Inputs:
//   - w, v: non-nil distinct internal operands; w is updated, v is read-only.
//
// Returns:
//   - Updated w; no significant carry leaves the final limb under the precondition.
//
// Determinism:
//   - Low-to-high carry propagation.
//
// Complexity:
//   - Time O(wideWords), Space O(1) auxiliary.
func (w *wide) add(v *wide) {
	var carry uint64 // No incoming carry at the least significant limb.
	for i := range w {
		w[i], carry = bits.Add64(w[i], v[i], carry) // Include the previous limb's carry exactly.
	}
}

// sub subtracts v from w under the invariant w >= v.
// It preserves exact nonnegative price differences and normalized quotient remainders.
// Inputs:
//   - w, v: non-nil distinct operands; w is mutable, v is read-only.
//
// Returns:
//   - Updated w; the final borrow is zero by the operand-order precondition.
//
// Determinism:
//   - Low-to-high borrow propagation.
//
// Complexity:
//   - Time O(wideWords), Space O(1) auxiliary.
//
// AI-Hints:
//   - Never call this routine on an unchecked negative difference.
func (w *wide) sub(v *wide) {
	var borrow uint64 // No incoming borrow at the least significant limb.
	for i := range w {
		w[i], borrow = bits.Sub64(w[i], v[i], borrow) // Propagate the exact borrow to the next limb.
	}
}

// difference returns the exact nonnegative price difference in common dyadic units.
// It selects magnitude addition or subtraction from the original endpoint signs.
//
// Implementation:
//   - Stage 1: decode both absolute magnitudes without rounding.
//   - Stage 2: subtract in magnitude order for equal signs, add for opposite signs.
//   - Stage 3: return a detached unsigned integer; signed zeros have zero magnitude.
//
// Inputs:
//   - hi, lo: finite ordered endpoints with hi >= lo.
//
// Returns:
//   - wide: (hi-lo)/2^-1074 exactly, at most 2099 bits.
//
// Determinism:
//   - The sign of zero cannot affect the result of an ordered difference.
//
// Complexity:
//   - Time O(wideWords), Space O(wideWords).
//
// AI-Hints:
//   - Opposite signs require addition of magnitudes, not subtraction.
func difference(hi, lo float64) wide {
	a, b := magnitude(hi), magnitude(lo) // Both are nonnegative, with no exponent rounding.
	if math.Signbit(hi) {
		b.sub(&a) // Negative endpoints reverse magnitude order; +0 as lo can only be equal zero.
		return b
	}
	if math.Signbit(lo) {
		a.add(&b) // Nonnegative hi minus nonpositive lo is the sum of magnitudes.
	} else {
		a.sub(&b) // Nonnegative endpoints preserve magnitude order.
	}
	return a
}

// bitLen locates the most significant one bit of w.
// The returned length supplies the initial normalization shift for an exact ratio.
// Inputs:
//   - w: non-nil, read-only unsigned integer.
//
// Returns:
//   - Zero for zero; otherwise one plus the index of the highest set bit.
//
// Determinism:
//   - Scan high-to-low and stop at the first nonzero limb.
//
// Complexity:
//   - Time O(wideWords) worst case, Space O(1).
func (w *wide) bitLen() int {
	for i := len(w) - 1; i >= 0; i-- {
		if w[i] != 0 {
			return i*wordBits + bits.Len64(w[i]) // Include all less significant limb positions.
		}
	}
	return 0 // No set bit exists.
}

// cmp compares two unsigned fixed-width integers without converting to float64.
// It supplies the exact ordering for quotient bits and midpoint decisions.
// Inputs:
//   - w, v: non-nil read-only integers, which may represent zero.
//
// Returns:
//   - -1 for w<v, +1 for w>v, zero for equality.
//
// Determinism:
//   - The first unequal limb in descending significance determines the comparison.
//
// Complexity:
//   - Time O(wideWords) worst case, Space O(1).
func (w *wide) cmp(v *wide) int {
	for i := len(w) - 1; i >= 0; i-- {
		if w[i] < v[i] {
			return -1 // Lower limbs cannot reverse a higher-limb inequality.
		}
		if w[i] > v[i] {
			return 1
		}
	}
	return 0 // Every limb agrees exactly.
}

// shiftLeft multiplies w by 2^n in place without losing any significant bit.
// It aligns the numerator's leading bit to the divisor before quotient extraction.
//
// Implementation:
//   - Stage 1: split n into whole-limb and intra-limb shifts.
//   - Stage 2: reconstruct destination limbs high-to-low to preserve unread sources.
//   - Stage 3: clear vacated low limbs.
//
// Inputs:
//   - w: non-nil mutable integer; n >= 0, with bitLen(w)+n <= 2112.
//
// Returns:
//   - Updated exact integer; no limb is read beyond the array bounds.
//
// Determinism:
//   - Fixed high-to-low destination order, then clear the low limbs.
//
// Complexity:
//   - Time O(wideWords), Space O(1).
//
// AI-Hints:
//   - Low-to-high writes would overwrite source limbs before they are consumed.
func (w *wide) shiftLeft(n int) {
	words, offset := n/wordBits, n%wordBits // Separate the coarse and fine shifts.
	for i := len(w) - 1; i >= words; i-- {
		j := i - words      // Source of this destination limb's low contribution.
		v := w[j] << offset // The native shift discards the spill into the next limb.
		if offset != 0 && j > 0 {
			v |= w[j-1] >> (wordBits - offset) // Recover the spill from the preceding limb.
		}
		w[i] = v // Higher destinations are written first to protect remaining sources.
	}
	for i := 0; i < words; i++ {
		w[i] = 0 // Whole-limb shifting introduces zeros at the least significant end.
	}
}

// double multiplies a bounded unsigned integer by two in place.
// A normalized remainder is below the divisor; its double needs at most 2100 bits.
// Inputs:
//   - w: non-nil mutable integer with no significant bit in the top capacity bit.
//
// Returns:
//   - Updated w, with no overflow under the capacity precondition.
//
// Determinism:
//   - Visit low limbs first and carry each high bit to the next limb.
//
// Complexity:
//   - Time O(wideWords), Space O(1).
func (w *wide) double() {
	var carry uint64 // The lowest bit of the shifted integer is zero.
	for i, v := range w {
		w[i] = v<<1 | carry         // Merge the carry from the previous limb into this limb.
		carry = v >> (wordBits - 1) // Retain the bit shifted out for the next limb.
	}
}

// exactRatio rounds an exact rational n/d to nearest-even binary64 exactly once.
// It normalizes the integer ratio and chooses the final normal or subnormal output grid.
//
// Implementation:
//   - Stage 1: handle zero and values provably below the half-minimum midpoint.
//   - Stage 2: align leading bits and, if needed, double once to reach [d,2*d).
//   - Stage 3: resolve the zero/subnormal midpoint or extract only retained quotient bits.
//
// Inputs:
//   - n: value-copy numerator; d: read-only denominator; 0 <= n <= d, d > 0.
//
// Returns:
//   - float64: finite value in [0,1], canonical +0 even after underflow.
//
// Determinism:
//   - Comparisons are exact integers, including midpoint ties; no intermediate float division.
//
// Complexity:
//   - Time O(w*p), p<=52 fraction steps, w=33; Space O(w), fixed for binary64.
//
// Notes:
//   - k is the nonnegative magnitude of the normalized ratio's leading exponent.
//   - The aligned numerator stays below 2*d, so its bit length is at most 2100.
//
// AI-Hints:
//   - Do not round a normal significand first and then shift it into subnormal range.
func exactRatio(n wide, d *wide) float64 {
	nLen := n.bitLen() // Zero has no leading bit and needs no quotient work.
	if nLen == 0 {
		return 0
	}
	k := d.bitLen() - nLen // Initial shift from the difference of leading-bit positions.
	if k > subnormalExponent+1 {
		return 0 // The ratio is strictly below half the minimum positive binary64.
	}
	n.shiftLeft(k) // Both operands now have the same leading-bit position.
	if n.cmp(d) < 0 {
		n.double() // One extra shift puts the normalized numerator in [d,2*d).
		k++        // Track the true exponent so final scaling restores the original ratio.
	}
	if k > subnormalExponent {
		// k=1075 describes [u/2,u); equality is the exact tie to even zero.
		if k == subnormalExponent+1 && n.cmp(d) > 0 {
			return math.SmallestNonzeroFloat64 // Strictly above the midpoint rounds to u.
		}
		return 0 // Exact midpoint or a smaller ratio rounds to canonical positive zero.
	}
	steps := fractionBits // Normal results retain 52 fractional bits after the leading one.
	if k > maxNormalShift {
		steps = subnormalExponent - k // Stop directly at the 2^-1074 subnormal grid.
	}
	return roundedQuotient(n, d, k, steps) // Round only once on the selected output grid.
}

// roundedQuotient extracts an exact normalized quotient and rounds from its final remainder.
// The input satisfies d <= n < 2*d and 0 <= steps <= 52; the grid exponent is -k-steps.
//
// Implementation:
//   - Stage 1: remove the leading one, leaving a remainder strictly smaller than d.
//   - Stage 2: double that remainder for each retained fractional bit and subtract d if admitted.
//   - Stage 3: compare twice the final remainder with d and resolve equality by quotient parity.
//   - Stage 4: place the rounded integer on the final binary64 grid.
//
// Inputs:
//   - n: normalized integer copy; d: positive read-only divisor; k, steps: selected grid.
//
// Returns:
//   - float64: correctly rounded ratio, including carry to a new binade or minimum normal.
//
// Determinism:
//   - Binary long division from most to least significant retained bit; ties-to-even.
//
// Complexity:
//   - Time O(w*(steps+1)), Space O(w) for the remainder copy, w=33.
//
// Notes:
//   - q <= 2^53 after rounding and therefore converts exactly to float64.
//   - Ldexp places q on a representable grid; it is not a second lossy rounding step.
//
// AI-Hints:
//   - Do not replace the exact remainder comparison with a float midpoint or epsilon.
func roundedQuotient(n wide, d *wide, k, steps int) float64 {
	n.sub(d)       // Remove the known leading one; the remainder is now in [0,d).
	q := uint64(1) // Accumulate only the retained integer significand bits.
	for i := 0; i < steps; i++ {
		n.double() // Bring down the next binary digit of the exact fractional remainder.
		q <<= 1    // Reserve the least significant position for that digit.
		if n.cmp(d) >= 0 {
			n.sub(d) // Emit a one and restore the invariant remainder < d.
			q++
		}
	}
	n.double() // Compare the discarded fractional tail with the exact half-grid midpoint.
	cmp := n.cmp(d)
	if cmp > 0 || (cmp == 0 && q&1 != 0) {
		q++ // Nearest integer, with an odd midpoint rounded toward its even neighbor.
	}
	return math.Ldexp(float64(q), -k-steps) // Exact integer conversion and final grid placement.
}
