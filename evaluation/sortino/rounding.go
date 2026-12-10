// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino rounds exact nonnegative rational squares to finite binary64.
// This file owns the output range and nearest-even rounding rules independently of moment accumulation.
package sortino

import (
	"math"
	"math/big"
)

const (
	// maxBinaryExponent is the exponent of the highest finite normal binade.
	maxBinaryExponent = 1023
	// maxSignificand is the all-ones 53-bit integer at the highest finite binade.
	maxSignificand = (1 << (fractionBits + 1)) - 1
)

// floorLog2Ratio returns floor(log2(num/den)) for strictly positive integers.
// Bit lengths give one of two adjacent candidates; an exact comparison selects it.
//
// Implementation:
//   - Stage 1: subtract the positive operands' bit lengths to obtain candidate h.
//   - Stage 2: align the smaller power-of-two scale without changing either operand.
//   - Stage 3: decrease h exactly when num/den < 2^h.
//
// Inputs:
//   - num, den: strictly positive read-only integers; zero is handled by the caller.
//
// Returns:
//   - The unique integer h such that 2^h <= num/den < 2^(h+1).
//
// Determinism:
//   - Exact shift and comparison, including equality at powers of two.
//
// Complexity:
//   - Time and Space O(1) on bounded-width operands; one scratch integer is used.
//
// AI-Hints:
//   - Avoid math.Log2 on an intermediate float64 quotient, which may be zero or infinite.
func floorLog2Ratio(num, den *big.Int) int {
	h := num.BitLen() - den.BitLen() // Candidate differs from the exact floor by at most one.
	var aligned big.Int
	if h >= 0 {
		aligned.Lsh(den, uint(h)) // Compare num against den*2^h without a quotient.
		if num.Cmp(&aligned) < 0 {
			h-- // Candidate power was strictly above the ratio.
		}
	} else {
		aligned.Lsh(num, uint(-h)) // Move a negative power to the numerator side exactly.
		if aligned.Cmp(den) < 0 {
			h-- // Candidate power was strictly above the ratio.
		}
	}
	return h
}

// roundRootRatio returns RN-even(signed sqrt(num/den)) from exact nonnegative
// num and positive den. It does not mutate its arguments. A strict exact range
// check precedes rounding; underflow to canonical +0 is a successful output.
//
// Implementation:
//   - Stage 1: handle exact zero, find the root binade and select its binary64 grid unit.
//   - Stage 2: scale the rational square and enforce the exact maximum finite magnitude.
//   - Stage 3: compute the floor integer root and compare the exact squared midpoint.
//   - Stage 4: reconstruct the binary64 significand and apply the sign only to nonzero output.
//
// Behavior highlights:
//   - A strict bound rejects exact magnitudes greater than MaxFloat64 even if rounded finite.
//   - The grid never becomes finer than 2^-1074, so subnormal and zero rounding share one rule.
//   - Equality at a midpoint selects the even integer significand; binade carry is exact.
//
// Inputs:
//   - num: nonnegative exact squared-ratio numerator; den: strictly positive denominator.
//   - negative: sign of the unsquared ratio, independent of its magnitude.
//
// Returns:
//   - Nearest-even signed coefficient, canonical +0 for exact or rounded zero.
//   - ErrOverflow with +0 when the exact magnitude exceeds the finite range.
//
// Determinism:
//   - All exponent, range and midpoint decisions use exact integer comparisons.
//
// Complexity:
//   - Time and Space O(1) for bounded binary64/machine-int operands; big-integer division,
//     square root and multiplication costs depend on their bounded operand widths.
//
// Notes:
//   - Private helper; num and den are read-only and already satisfy their mathematical domain.
//   - Output reconstruction has no additional rounding because the integer is at most 2^53.
//
// AI-Hints:
//   - Do not replace the exact midpoint comparison with a fixed-precision sqrt or epsilon.
//   - Do not reuse a rounded per-period value to form the annualized ratio.
func roundRootRatio(num, den *big.Int, negative bool) (float64, error) {
	// Stage 1: exact zero needs no logarithm or square root.
	if num.Sign() == 0 {
		return 0, nil
	}
	// Arithmetic right shift implements floor division even for negative h.
	exponent := floorLog2Ratio(num, den) >> 1
	if exponent > maxBinaryExponent { // Every root in a higher binade is out of range.
		return 0, ErrOverflow
	}
	unit := max(exponent-fractionBits, binary64Unit) // Clamp the grid, not the result magnitude.
	// Stage 2: scale the rational square so its square root is the output significand.
	var a, b big.Int
	a.Set(num) // Detach scratch from the read-only exact ratio.
	b.Set(den)
	// Scaling the root by 2^-unit scales its square by 2^(-2*unit).
	// The admitted grid [-1074, 971] bounds the unsigned shift by 2148 bits,
	// including on 32-bit Go. Convert only the nonnegative magnitude before doubling.
	if unit >= 0 {
		b.Lsh(&b, 2*uint(unit)) // Scale the denominator by 2^(2*unit).
	} else {
		a.Lsh(&a, 2*uint(-unit)) // Negation is safe in the admitted grid; scale the numerator.
	}
	if exponent == maxBinaryExponent { // Only the highest finite binade needs this exact endpoint test.
		var limit big.Int
		limit.SetUint64(maxSignificand) // Maximum finite integer significand in this grid.
		limit.Mul(&limit, &limit)       // Square for comparison against the squared ratio.
		limit.Mul(&limit, &b)           // Cross-multiply to avoid fractional division.
		if a.Cmp(&limit) > 0 {
			return 0, ErrOverflow
		}
	}
	// Stage 3: floor(sqrt(a/b)) == floor(sqrt(floor(a/b))). The midpoint is q+1/2;
	// compare its square exactly using 4*a versus b*(2*q+1)^2.
	var q, midpoint, fourA big.Int
	q.Quo(&a, &b)                      // Exact integer quotient, discarding only a fraction below the next integer.
	q.Sqrt(&q)                         // Floor integer root; truncating the quotient cannot change this floor.
	midpoint.Lsh(&q, 1)                // Form 2*q without overflow.
	midpoint.SetBit(&midpoint, 0, 1)   // Add one to the even integer: 2*q+1.
	midpoint.Mul(&midpoint, &midpoint) // Square the doubled midpoint.
	midpoint.Mul(&midpoint, &b)        // Cross-multiply by the positive rational denominator.
	fourA.Lsh(&a, 2)                   // Compare against four times the numerator without division.
	cmp := fourA.Cmp(&midpoint)        // Distinguish below, exactly at, and above the midpoint.
	if cmp > 0 || (cmp == 0 && q.Bit(0) == 1) {
		q.Add(&q, big.NewInt(1)) // Round up above midpoint or on an odd-lower tie.
	}
	// Stage 4: q <= 2^53 is exactly representable; Ldexp only applies the grid scale.
	// The exact range check and selected grid exclude infinity and double rounding.
	value := math.Ldexp(float64(q.Uint64()), unit)
	if negative && value != 0 { // Preserve the mathematical sign without producing negative zero.
		value = -value
	}
	return value, nil
}
