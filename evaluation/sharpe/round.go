// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe rounds exact nonnegative rational roots to binary64 without double rounding.
// Integer quotient, integer square root and one exact midpoint comparison determine the result.
package sharpe

import (
	"math"
	"math/big"
)

// floorLog2 returns floor(log2(num/den)) for strictly positive integers.
// Bit lengths bracket the answer within one; a shifted exact comparison selects it.
// Inputs: positive num and den, read-only; no zero denominator is admitted here.
// Returns: a signed binary exponent, without logarithms or floating conversion.
// Complexity: O(b) work and scratch for the bounded integer widths.
// AI-Hints: the bit-length difference alone is only an upper bound.
func floorLog2(num, den *big.Int) int {
	exponent := num.BitLen() - den.BitLen() // Candidate exponent or one above the exact floor.
	var shifted big.Int
	if exponent >= 0 {
		shifted.Lsh(den, uint(exponent)) // Nonnegative by the branch; compare num to den*2^e.
		if num.Cmp(&shifted) < 0 {
			return exponent - 1
		}
	} else {
		shifted.Lsh(num, uint(-exponent)) // Width is bounded by the finite-input domain.
		if shifted.Cmp(den) < 0 {
			return exponent - 1
		}
	}
	return exponent
}

// quantizedRoot rounds sqrt(num/den)*2^(-unit) to its nearest-even integer.
// The caller chooses the local binary64 spacing, including the subnormal lattice.
// Implementation:
//   - Stage 1: scale the exact fraction by 2^(-2*unit) using integer shifts.
//   - Stage 2: integer quotient followed by floor square root locates the lower lattice point.
//   - Stage 3: compare 4N with D*(2m+1)^2 to choose nearest, breaking ties toward even.
//
// Behavior highlights:
//   - roundedRoot admits unit in [-1074, 971] after its exact finite-range check and spacing selection.
//   - The shift magnitude is converted before doubling, so no signed product is converted to uint.
//
// Inputs: positive rational, admitted binary64 unit exponent; neither input is mutated.
// Returns: nonnegative rounded lattice index (at most 2^53 for admitted binary64 roots).
// Determinism: exact quotient, square root and nearest-even midpoint decision.
// Complexity: bounded integer shifts, quotient, square root and products; O(b) workspace.
// AI-Hints:
//   - Never round the quotient to nearest before taking its floor square root.
//   - Preserve the sign split and convert only the nonnegative unit magnitude before doubling.
func quantizedRoot(num, den *big.Int, unit int) uint64 {
	var n, d, lower, midpoint big.Int
	n.Set(num) // Copy before shifting, preserving the exact rational for annualization.
	d.Set(den)
	// Scaling the root by 2^-unit scales its square by 2^(-2*unit).
	// The admitted unit range bounds either unsigned shift by 2148 bits, even on 32-bit Go.
	if unit >= 0 {
		d.Lsh(&d, 2*uint(unit)) // Nonnegative unit: scale the denominator by 2^(2*unit).
	} else {
		n.Lsh(&n, 2*uint(-unit)) // Negative unit: negate within the admitted range, then double in uint.
	}
	lower.Quo(&n, &d)  // floor(N/D) because both operands are positive.
	lower.Sqrt(&lower) // floor(sqrt(floor(N/D))) = floor(sqrt(N/D)).
	midpoint.Lsh(&lower, 1)
	midpoint.Add(&midpoint, big.NewInt(1)) // Numerator of m+1/2.
	midpoint.Mul(&midpoint, &midpoint)
	midpoint.Mul(&midpoint, &d)
	n.Lsh(&n, 2) // Exact comparison with squared midpoint; avoids approximating sqrt.
	cmp := n.Cmp(&midpoint)
	if cmp > 0 || (cmp == 0 && lower.Bit(0) != 0) {
		lower.Add(&lower, big.NewInt(1)) // Above halfway or halfway with odd lower lattice index.
	}
	return lower.Uint64() // At most 53 significant bits, plus the exact carry 2^53.
}

// roundedRoot rounds the signed square root of an exact nonnegative rational.
// It checks the strict finite-result domain before selecting the binary64 lattice.
// Implementation:
//   - Stage 1: canonicalize exact zero; reject mathematical magnitudes above MaxFloat64.
//   - Stage 2: derive the root binade and clamp only the spacing to the subnormal quantum.
//   - Stage 3: round the lattice index exactly and apply its sign without negative zero.
//
// Inputs: q >= 0 and sign of the original exact numerator; q remains read-only.
// Returns: nearest-even binary64 magnitude with sign, or canonical +0 for a rounded zero.
// Errors: ErrOverflow if sqrt(q) > MaxFloat64, even if rounding would otherwise yield MaxFloat64.
// Determinism: exact exponent and midpoint decisions; no platform sqrt approximation.
// Complexity: fixed number of bounded-width big.Int/big.Rat operations, O(b) workspace.
// AI-Hints: don't replace the exact midpoint or strict range check with a float64 approximation.
func roundedRoot(q *big.Rat, sign int) (float64, error) {
	if q.Sign() == 0 {
		return 0, nil // A zero mean with positive variance is defined, not zero_variance.
	}
	var maxSquare big.Rat
	maxSquare.SetFloat64(math.MaxFloat64)
	maxSquare.Mul(&maxSquare, &maxSquare)
	if q.Cmp(&maxSquare) > 0 {
		return 0, ErrOverflow // The exact required output lies outside the finite domain.
	}
	// Arithmetic right shift implements floor(e/2), also for negative odd e.
	rootExponent := floorLog2(q.Num(), q.Denom()) >> 1
	unit := max(rootExponent-fractionBits, minQuantumExponent) // Uniform subnormal spacing.
	index := quantizedRoot(q.Num(), q.Denom(), unit)
	v := math.Ldexp(float64(index), unit) // Index <= 2^53: conversion and binary scaling are exact.
	if sign < 0 && v != 0 {
		v = -v // Preserve negative defined values without publishing negative zero.
	}
	return v, nil
}
