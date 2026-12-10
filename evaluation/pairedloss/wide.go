// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines the fixed-width exact arithmetic boundary.
// This file implements finite binary64 decoding, unsigned word operations and publication.
package pairedloss

import (
	"math"
	"math/bits"
)

// wide stores little-endian words in units of the minimum binary64 subnormal.
// The 13 physical padding bits are never populated by admitted arithmetic.
type wide [sumWords]uint64

// shifted inserts a single word at an arbitrary admitted bit offset.
// All current offsets are in [0,2045]; even a full 64-bit word then fits in 34 limbs.
// The upper limb is written only for a nonzero offset within its word. O(1) time, O(W) value storage.
func shifted(v uint64, shift uint64) (out wide) {
	// Keep offsets unsigned: Go accepts uint64 array indices and shift counts.
	i, off := shift/wordBits, shift%wordBits
	// Store the low part in its containing limb and spill only when needed.
	out[i] = v << off
	if off != 0 {
		out[i+1] = v >> (wordBits - off)
	}
	return out
}

// magnitude decodes a finite binary64 magnitude as an exact multiple of 2^-1074.
// Inputs have been admitted by validateRow, or are finite internal constants.
// The 11-bit exponent is already unsigned; no narrowing conversion is needed.
// O(1) arithmetic and O(W) fixed result storage; sign is handled by loss.
func magnitude(v float64) wide {
	raw := math.Float64bits(v)
	// The exponent mask excludes the sign bit and retains only the encoded order.
	exp := (raw >> fractionBits) & exponentMask
	mantissa := raw & fractionMask
	// Subnormal significands already have the correct integer units.
	if exp == 0 {
		return shifted(mantissa, 0)
	}
	// Normal significands include the implicit leading bit.
	return shifted(mantissa|hiddenBit, exp-1)
}

// add accumulates exact words from least to most significant.
// A carry is forwarded to the next word. The admitted sum/count bound proves
// no final carry; this helper may also safely double a magnitude in place.
// Time O(W), auxiliary space O(1).
func (w *wide) add(v *wide) {
	var carry uint64
	for i := range w {
		w[i], carry = bits.Add64(w[i], v[i], carry)
	}
}

// sub subtracts an ordered magnitude from least to most significant.
// The caller proves w >= v, so no final borrow is possible. O(W) time, O(1) scratch.
func (w *wide) sub(v *wide) {
	var borrow uint64
	for i := range w {
		w[i], borrow = bits.Sub64(w[i], v[i], borrow)
	}
}

// cmp compares integer magnitudes from most to least significant word.
// The first unequal limb determines the entire ordering; equal limbs are skipped.
// Worst-case O(W) time and O(1) scratch.
func (w *wide) cmp(v *wide) int {
	for i := sumWords - 1; i >= 0; i-- {
		if w[i] < v[i] {
			return -1
		}
		if w[i] > v[i] {
			return 1
		}
	}
	return 0
}

// difference returns |left-right| and whether the exact signed difference is negative.
// Ordering precedes subtraction to avoid unsigned wrap; equal magnitudes use positive sign.
// Both operands remain unchanged. O(W) time and O(W) result storage.
func difference(left, right *wide) (wide, bool) {
	if left.cmp(right) < 0 {
		out := *right
		out.sub(left)
		return out, true
	}
	out := *left
	out.sub(right)
	return out, false
}

// loss returns the exact absolute distance from an already decoded actual value.
// Same signs require ordered subtraction; opposite signs require addition. Signed
// input zero needs no special case because its magnitude is zero. O(W) time/storage.
func loss(actual *wide, actualNegative bool, forecast float64) wide {
	f := magnitude(forecast)
	// Opposite signs add magnitudes; the result may exceed MaxFloat64.
	if actualNegative != (math.Float64bits(forecast)&signMask != 0) {
		f.add(actual)
		return f
	}
	out, _ := difference(&f, actual)
	return out
}

// losses decodes the actual once and computes both exact absolute errors.
// The caller admits all three finite values and the complete intersection first.
// Each returned loss can exceed MaxFloat64 without exceeding the 2099-bit bound.
// O(W) time and fixed O(W) scratch; no dynamic numeric buffer.
func losses(r Row) (wide, wide) {
	actual := magnitude(r.Actual)
	negative := math.Float64bits(r.Actual)&signMask != 0
	return loss(&actual, negative, r.Model), loss(&actual, negative, r.Baseline)
}

// mulCount multiplies a magnitude by a count within the 2163-bit bound.
// Each high product plus the low-word carry is representable in one word:
// hi <= MaxUint64-1, and the propagated carry bit is at most one.
// Used by restore to construct the exact per-side ceiling. O(W) time, O(1) scratch.
func (w *wide) mulCount(n uint64) {
	var carry uint64
	for i := range w {
		hi, lo := bits.Mul64(w[i], n)
		lo, c := bits.Add64(lo, carry, 0)
		w[i], carry = lo, hi+c
	}
}

// divide returns integer quotient and remainder for a nonzero divisor.
// Descending long division maintains rem < divisor before every bits.Div64.
// A positive divisor is guaranteed by the publication denominator; the invariant
// also proves the two-word quotient fits in one word. O(W) time and quotient space.
func (w *wide) divide(n uint64) (q wide, rem uint64) {
	if n == 1 {
		return *w, 0
	}
	for i := sumWords - 1; i >= 0; i-- {
		q[i], rem = bits.Div64(rem, w[i], n)
	}
	return q, rem
}

// bitLen returns the number of significant bits; zero has length zero.
// Locate the highest nonzero word, then count its bits. O(W) worst-case time, O(1) scratch.
func (w *wide) bitLen() int {
	for i := sumWords - 1; i >= 0; i-- {
		if w[i] != 0 {
			return i*wordBits + bits.Len64(w[i])
		}
	}
	return 0
}

// high extracts up to 53 significant bits starting at shift.
// The caller chooses shift from bitLen, so the returned word fits exactly.
// Merge the adjacent word only when the extraction crosses a limb. O(1) time/space.
func (w *wide) high(shift int) uint64 {
	i, off := shift/wordBits, shift%wordBits
	v := w[i] >> off
	if off != 0 && i+1 < sumWords {
		v |= w[i+1] << (wordBits - off)
	}
	return v
}

// below reports whether any bit strictly below pos is set.
// Whole-word and partial-word tests avoid lossy shifts of the complete number.
// An exact limb boundary has off=0 and therefore no partial-word bits. O(W) time, O(1) scratch.
func (w *wide) below(pos int) bool {
	i, off := pos/wordBits, pos%wordBits
	for j := 0; j < i; j++ {
		if w[j] != 0 {
			return true
		}
	}
	return w[i]&((uint64(1)<<off)-1) != 0
}

// round publishes (w/n)*2^-1074, with one exact nearest-even decision.
// The boolean is false only when rounding would produce infinity.
//
// Implementation:
//   - Stage 1: Divide the exact magnitude by the positive denominator, retaining remainder.
//   - Stage 2: Select the subnormal grid or the 53-bit normal significand grid;
//     use guard, sticky, remainder and retained parity to resolve the exact midpoint.
//   - Stage 3: Normalize a rounding carry, reject a rounded infinity, and scale
//     the exactly representable significand. Apply the sign only to nonzero values.
//
// Determinism: integer decisions only until final exact conversion.
// Complexity: O(W) time and O(W) quotient storage, W=34.
// AI-Hints: do not convert the quotient or the remainder to float64 before deciding
// the rounding direction; a nonzero remainder can break an otherwise exact tie.
func (w *wide) round(n uint64, negative bool) (float64, bool) {
	q, rem := w.divide(n)
	// Keep all subnormal bits or the leading 53 bits of a normal quotient.
	shift := max(0, q.bitLen()-(fractionBits+1))
	sig := q.high(shift)
	var up bool
	if shift == 0 {
		// Comparing r with n-r avoids overflow from computing 2*r.
		up = rem > n-rem || (rem == n-rem && sig&1 != 0)
	} else {
		// The guard bit marks half an ulp; sticky quotient bits and rational
		// remainder distinguish exact ties from values strictly above half.
		guard := shift - 1
		half := q[guard/wordBits]&(uint64(1)<<(guard%wordBits)) != 0
		up = half && (rem != 0 || q.below(guard) || sig&1 != 0)
	}
	// Increment at most once; the retained parity resolves an exact midpoint.
	if up {
		sig++
	}
	// Carry may cross a binade, including the final finite binade.
	if sig == hiddenBit<<1 {
		sig >>= 1
		shift++
	}
	// A rounded zero is always +0, even for an exact negative numerator.
	if sig == 0 {
		return 0, true
	}
	// The largest finite encoded exponent is 2046, giving unit shift 2045.
	// A carry into shift 2046 would encode infinity, not a finite result.
	if shift >= exponentMask-1 {
		return 0, false
	}
	// With the rounding complete, sig is <= 53 bits. Ldexp scales an exactly
	// representable integer by a power of two to an already representable value;
	// there is no second rounding, even at the subnormal boundary.
	value := math.Ldexp(float64(sig), shift-unitShift)
	if negative {
		value = -value
	}
	return value, true
}
