// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino accumulates exact first and lower second moments.
// This file converts finite binary64 operands to a common integer grid and retains no history.
package sortino

import (
	"math"
	"math/big"
)

const (
	// fractionBits is the stored binary64 fraction width; normals have one extra hidden bit.
	fractionBits = 52
	// fractionMask extracts the stored fraction without exponent or sign.
	fractionMask = (1 << fractionBits) - 1
	// exponentMask isolates the 11-bit biased exponent; all ones is nonfinite.
	exponentMask = 0x7ff
	// signBit identifies the sign field of a binary64 encoding.
	signBit = 63
	// binary64Unit is the smallest subnormal's binary exponent, the common exact grid.
	binary64Unit = -1074
)

// setUnits decodes an admitted finite binary64 as an integer times 2^-1074.
// The hidden bit exists only for normals; signed zero decodes to integer zero.
//
// Implementation:
//   - Stage 1: separate the stored exponent and fraction from the binary64 bits.
//   - Stage 2: restore the implicit leading bit for normals, and align to the 2^-1074 grid.
//   - Stage 3: apply the sign and overwrite dst with the exact signed integer.
//
// Behavior highlights:
//   - A subnormal's stored fraction already counts units of 2^-1074.
//   - A normal's integer coefficient is (2^52+fraction) shifted by biased exponent minus one.
//   - No floating subtraction, multiplication, overflow or underflow occurs.
//
// Inputs:
//   - dst: caller-owned reusable integer; x: a finite, previously validated binary64.
//
// Returns:
//   - Writes I such that x = I * 2^-1074 exactly; no return or error on the admitted domain.
//
// Determinism:
//   - Bit decoding is exact for both signs and every finite exponent.
//
// Complexity:
//   - Time and Space O(1) on binary64; at most 2098 coefficient bits, scratch can be reused.
//
// Notes:
//   - dst must not be nil. This private operation assumes validation has excluded NaN/Inf.
//
// AI-Hints:
//   - Do not apply the hidden bit to subnormals or convert a wide excess to float64.
func setUnits(dst *big.Int, x float64) {
	// Stage 1: decode fields without any rounding arithmetic.
	bits := math.Float64bits(x)
	exponent := uint((bits >> fractionBits) & exponentMask)
	mantissa := bits & fractionMask
	// Stage 2: the normal exponent shift is E-1 on the common subnormal grid.
	if exponent != 0 {
		mantissa |= 1 << fractionBits // Recover the implicit leading one.
		exponent--                    // Normal E=1 has exactly the same unit as subnormal E=0.
	}
	dst.SetUint64(mantissa) // Overwrite prior scratch contents and clear its sign.
	dst.Lsh(dst, exponent)  // Restore the exact power of two; exponent is bounded by 2045.
	// Stage 3: big.Int canonicalizes either signed zero to integer zero.
	if bits>>signBit != 0 {
		dst.Neg(dst)
	}
}

// moments stores exact sums at scales 2^-1074 and 2^-2148. Scratch integers
// are reused within one call; no observation history is stored. Do not copy
// this struct after use: big.Int values must not be shallow-copied.
type moments struct {
	// sum is the signed first moment A in units of 2^-1074.
	sum big.Int
	// lowerSquares is the nonnegative lower second moment B in units of 2^-2148.
	lowerSquares big.Int
	// excess and target hold one pair in integer units; neither is published.
	excess, target big.Int
	// square holds the exact scaled negative square, reused across observations.
	square big.Int
}

// add consumes one finite aligned pair. Positive and zero excess still count
// toward n in finalization; only negative excess contributes to lowerSquares.
//
// Implementation:
//   - Stage 1: skip exact equality or decode both finite operands and subtract in integer units.
//   - Stage 2: add the signed difference to the first moment before testing its sign.
//   - Stage 3: for a negative difference, square its reduced integer magnitude and restore its scale.
//
// Behavior highlights:
//   - The equality shortcut includes signed zeros and cannot discard a negative exact excess.
//   - Factoring powers of two reduces multiplication work without rounding or changing the scale.
//   - No count of negative observations is used as a normalization factor.
//
// Inputs:
//   - value, target: a matched pair of finite, read-only per-period fractions.
//
// Returns:
//   - Updates both moments in place; neither input is retained and no ratio is published here.
//
// Determinism:
//   - Exact addition is order independent; sign selection uses the exact difference.
//
// Complexity:
//   - Time O(1) bounded-width operations per pair; Space O(1) reused scratch.
//   - Excess is at most 2099 bits; squared excess at most 4198 bits before summation.
//
// Notes:
//   - Only the calling scan validates inputs and determines the full observation count.
//
// AI-Hints:
//   - Never round value-target before updating either moment, or square positive excess.
func (m *moments) add(value, target float64) {
	// Stage 1: equal finite operands have exact zero excess, including opposite signed zeros.
	if value == target {
		return // Exact zero contributes neither moment.
	}
	setUnits(&m.excess, value)         // Decode return independently, even when their difference is too wide.
	setUnits(&m.target, target)        // Decode MAR on the identical integer grid.
	m.excess.Sub(&m.excess, &m.target) // Form exact excess, not a rounded binary64 subtraction.
	// Stage 2: every nonzero excess contributes to the numerator, regardless of sign.
	m.sum.Add(&m.sum, &m.excess)
	if m.excess.Sign() >= 0 {
		return // A nonnegative excess contributes zero to the lower second moment.
	}
	// Stage 3: strip trailing powers of two before squaring. This keeps typical
	// financial data in a short mantissa without discarding a single bit.
	m.excess.Abs(&m.excess)                        // Only scratch changes sign; the signed sum is already complete.
	shift := m.excess.TrailingZeroBits()           // Factor 2^shift from the nonzero magnitude.
	m.excess.Rsh(&m.excess, shift)                 // Exact division, since every removed bit is zero.
	m.square.Mul(&m.excess, &m.excess)             // Square the reduced integer, not the wide grid coefficient.
	m.square.Lsh(&m.square, 2*shift)               // Squaring doubles the factored exponent.
	m.lowerSquares.Add(&m.lowerSquares, &m.square) // Accumulate on the common squared grid.
}
