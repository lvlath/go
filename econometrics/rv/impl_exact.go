// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv measures variation on scheduled return intervals.
// This file owns exact dyadic decoding and bounded rolling product arithmetic.
package rv

import (
	"math"
	"math/big"
)

// magnitudeParts decomposes the absolute value of an admitted finite binary64.
// The returned significand and shift encode |x| = m*2^(shift-1074).
// Implementation:
//   - Extract the exponent and fraction without consulting the sign bit.
//   - Restore the hidden bit for normals; subnormals already use minimum units.
//
// Behavior highlights: both signed zeros yield the same integer zero.
// Inputs: x must be finite; validation precedes arithmetic.
// Returns: an at-most-53-bit significand and a nonnegative integer shift.
// Errors: none for the finite operands established by admission.
// Determinism: exact IEEE-754 bit decomposition; no floating arithmetic.
// Complexity: O(1) time and space, with no allocations.
// AI-Hints: the normal shift is encodedExponent-1, not the unbiased exponent.
func magnitudeParts(x float64) (uint64, uint) {
	// Masking the exponent and fraction discards the sign, including signed zero.
	bits := math.Float64bits(x)
	exponent := (bits >> fractionBits) & exponentMask
	mantissa := bits & fractionMask
	// A normal significand has an implicit leading one. Subnormal fractions do not.
	if exponent != 0 {
		// The encoded exponent is in [1,2046], hence the unsigned shift is safe.
		return mantissa | hiddenBit, uint(exponent - 1)
	}
	// A subnormal already counts units of 2^-1074; no hidden bit or shift applies.
	return mantissa, 0
}

// magnitude reconstructs the exact nonnegative integer in minimum-return units.
// It is used when neighboring root candidates must be added before squaring.
// Implementation:
//   - Decode the unsigned significand and exact shift.
//   - Overwrite dst and shift left without floating-point arithmetic.
//
// Inputs: dst is private reusable scratch; x is finite.
// Returns: dst is overwritten with |x|*2^1074, including canonical zero.
// Determinism: exact integer magnitude, independent of the input sign bit.
// Complexity: O(L) time and scratch, L<=33 machine words on amd64.
// AI-Hints: the result is in return units, not product units; square only after adding midpoint endpoints.
func magnitude(dst *big.Int, x float64) {
	mantissa, shift := magnitudeParts(x)
	dst.SetUint64(mantissa)
	dst.Lsh(dst, shift)
}

// productScratch owns reusable operands and one exact product in 2^-2148 units.
// Multiplying two short significands before shifting avoids wide zero limbs in
// multiplication without changing the integer, including at subnormal inputs.
type productScratch struct {
	x, y, product big.Int
}

// set computes an exact absolute product in the accumulator's integer scale.
// Implementation:
//   - Decode the two operands to short significands and shifts.
//   - Multiply the significands, then shift by the sum of their exponents.
//
// Inputs: finite x and y; scratch is confined to one Compute invocation.
// Returns: a borrowed pointer to the product, valid until the next set call.
// Determinism: integer multiplication and shifting are exact.
// Complexity: constant-size significand multiplication plus O(L) shifting,
// where L is the bounded product width (at most 4196 bits).
// AI-Hints: do not multiply x*y in binary64, even for apparently small values.
func (s *productScratch) set(x, y float64) *big.Int {
	mx, sx := magnitudeParts(x)
	my, sy := magnitudeParts(y)
	s.x.SetUint64(mx)
	s.y.SetUint64(my)
	// The integer product is at most 106 bits before the final exact shift.
	s.product.Mul(&s.x, &s.y)
	s.product.Lsh(&s.product, sx+sy)
	return &s.product
}

// exactWindow owns the nonnegative square and adjacent-product sums.
// Both sums have at most 4216 bits; there are no per-row retained operands.
type exactWindow struct {
	a, c    big.Int
	scratch productScratch
}

// clear discards the active segment but permits reuse of allocated wide storage.
// It resets both sums together so a later valid observation cannot bridge a gap.
// Complexity: O(1) time; existing scratch capacity remains local to the call.
func (s *exactWindow) clear() {
	s.a.SetUint64(0)
	s.c.SetUint64(0)
}

// update adds or removes one exact product from the selected nonnegative sum.
// Removal is admitted only for an existing term of a complete trailing window.
// Implementation: form the product, then subtract or add without rounding.
// Inputs: sum is A or C; x,y are finite; remove selects an existing term.
// Returns: sum is updated in place; the temporary product is not retained.
// Determinism: exact integer addition/subtraction; no cancellation of low bits.
// Complexity: O(L) time and bounded scratch for the 4216-bit sums.
// AI-Hints: remove the old left-boundary pair as well as its departing square.
func (s *exactWindow) update(sum *big.Int, x, y float64, remove bool) {
	// The scratch result is borrowed only until this addition or subtraction completes.
	product := s.scratch.set(x, y)
	if remove {
		// A guarded full-window exit proves that this term is already included.
		sum.Sub(sum, product)
	} else {
		// Only admitted terms within the active segment can enter the sum.
		sum.Add(sum, product)
	}
}
