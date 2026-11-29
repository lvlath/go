// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe implements exact dyadic centered accumulation and rational ratio formation.
// Common binary scaling cancels, preserving variance even beyond the float64 intermediate range.
package sharpe

import (
	"math"
	"math/big"
)

const (
	fractionBits       = 52 // Explicit fraction width in IEEE 754 binary64.
	fractionMask       = (1 << fractionBits) - 1
	exponentMask       = 0x7ff // Eleven exponent bits; nonfinite inputs are rejected before decoding.
	signBitIndex       = 63
	minQuantumExponent = -1074 // Smallest positive binary64 is 2^(-1074).
)

// scaledInteger writes the exact signed coefficient of x in units of 2^-1074.
// All admitted finite binary64 numbers, including subnormals, are integer multiples of that unit.
// Implementation:
//   - Stage 1: extract the sign, biased exponent and fraction from the bit representation.
//   - Stage 2: restore the hidden leading bit for normal numbers and derive the integer shift.
//   - Stage 3: shift exactly and apply the sign; either signed zero maps to integer zero.
//
// Inputs: finite x; z is caller-owned reusable scratch.
// Returns: z overwritten; no alias to input or external state.
// Errors: none; callers must reject nonfinite values first.
// Determinism: exact bit decoding, independent of floating-point subtraction.
// Complexity: O(b) word work/space for bounded coefficient width b <= 2098 bits.
// AI-Hints: do not convert through decimal strings or scale in float64.
func scaledInteger(z *big.Int, x float64) {
	bits := math.Float64bits(x) // Preserve every represented input bit.
	exponent := uint((bits >> fractionBits) & exponentMask)
	significand := bits & fractionMask
	if exponent != 0 { // Normals have an implicit leading one; subnormals do not.
		significand |= 1 << fractionBits
		exponent-- // In 2^-1074 units, the normal shift is biased exponent minus one.
	}
	z.SetUint64(significand)
	z.Lsh(z, exponent) // No floating underflow or overflow can occur.
	if bits>>signBitIndex != 0 {
		z.Neg(z) // big.Int has no negative-zero representation.
	}
}

// moments owns exact centered sums and reusable scratch for a single invocation.
// anchor=E[0], sum=Σ(E[i]-anchor), squares=Σ(E[i]-anchor)^2 in common dyadic units.
// The remaining integers are scratch; no observation history or shared state is stored.
// For n <= MaxInt, accumulator widths grow only with log2(n), bounded by machine word size.
type moments struct {
	anchor, sum, squares big.Int // Persistent exact center and first/second centered moments.
	a, b, delta, square  big.Int // Reused per-pair operands and square; never escape the kernel.
}

// add accumulates one finite matched pair at its original zero-based index.
// Centering at the first exact excess preserves low-order differences before squaring.
// Implementation:
//   - Stage 1: decode both inputs into the same integer scale.
//   - Stage 2: subtract exactly, initialize the anchor once, and center the new excess.
//   - Stage 3: add the centered delta and its square into the two exact sums.
//
// Inputs: i in ascending order starting at zero; r and rf finite fractions.
// Returns: updates only the invocation-local receiver; no history retained.
// Errors: none after validation; integer widths are bounded by input domain and count.
// Determinism: exact integer moments are independent of summation order after recentering.
// Complexity: O(M(b)) word-arithmetic cost per row, bounded O(b) workspace; M is multiplication cost.
// AI-Hints: never center an already rounded or overflowing float64 excess.
func (m *moments) add(i int, r, rf float64) {
	scaledInteger(&m.a, r)
	scaledInteger(&m.b, rf)
	m.delta.Sub(&m.a, &m.b) // E = R-RF, including opposite MaxFloat64 operands.
	if i == 0 {
		m.anchor.Set(&m.delta) // Set copies the integer, so later scratch changes cannot shift the anchor.
	}
	m.delta.Sub(&m.delta, &m.anchor) // Exact centered D, even for large offsets or tiny spreads.
	m.sum.Add(&m.sum, &m.delta)
	m.square.Mul(&m.delta, &m.delta) // Compute D² before reusing delta on the next pair.
	m.squares.Add(&m.squares, &m.square)
}

// ratioSquared forms the exact rational square of Sharpe and its separate sign.
// With B=n*anchor+sum and V=n*squares-sum², S²=B²*(n-ddof)/(n*V).
// Implementation:
//   - Stage 1: derive the nonnegative central numerator V and detect exact constant excess.
//   - Stage 2: reconstruct the exact signed excess sum B; retain its sign before squaring.
//   - Stage 3: construct a nonnegative rational using the selected variance divisor.
//
// Inputs: n >= 2 and ddof in {0,1}; moments contain exactly n admitted pairs.
// Returns: nil,0 for zero variance; otherwise a fresh mutable rational and sign in {-1,0,1}.
// Errors: none; this stage never converts to binary64 or divides by a zero denominator.
// Determinism: integer identity is invariant to the selected first observation.
// Complexity: bounded integer products, rational normalization and O(b) workspace.
// AI-Hints: exact V=0 is the sole zero-variance gate; no epsilon or approximate raw variance.
func (m *moments) ratioSquared(n, ddof int) (*big.Rat, int) {
	count := big.NewInt(int64(n)) // n comes from len; int always fits int64 on supported Go platforms.
	var d, t, s big.Int
	d.Mul(count, &m.squares)
	t.Mul(&m.sum, &m.sum)
	d.Sub(&d, &t) // V = nQ-T² = n times the centered sum of squares in integer units.
	if d.Sign() == 0 {
		return nil, 0 // Avoid constructing a rational with zero denominator.
	}
	s.Mul(count, &m.anchor)
	s.Add(&s, &m.sum) // B reconstructs the exact uncentered sum.
	sign := s.Sign()
	t.Mul(&s, &s)
	t.Mul(&t, big.NewInt(int64(n-ddof))) // Apply the requested variance divisor in the numerator.
	d.Mul(&d, count)                     // nV; positive by the nonconstant-input invariant.
	return new(big.Rat).SetFrac(&t, &d), sign
}
