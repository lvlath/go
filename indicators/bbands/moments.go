// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands reduces complete windows using exact centered integer numerators.
// This file owns dyadic representation and the bounds that make compact arithmetic safe.
package bbands

import (
	"context"
	"math"
	"math/big"
	"math/bits"
)

const (
	// compactLimit bounds the two passes to 1024 observations between context polls.
	// Together with compactBound it also bounds every signed residual below 2^63.
	compactLimit = 512
	// compactBound is the exclusive magnitude limit for a scaled binary64 sample.
	// Differences are strictly below 2^54; 512 squared residuals need fewer than 136 bits.
	compactBound = 1 << 53
	// binary64Unit is the exponent of the smallest positive binary64 subnormal.
	// Every finite binary64 value is an integer multiple of this universal unit.
	binary64Unit = -1074
	// fractionBits counts the explicitly stored fraction bits in IEEE binary64.
	fractionBits = 52
	// fractionMask extracts the stored fraction, excluding the implicit normal leading bit.
	fractionMask = (1 << fractionBits) - 1
	// exponentMask extracts the eleven biased exponent bits.
	exponentMask = 0x7ff
	// significandBits includes the implicit leading bit of normal binary64 values.
	significandBits = fractionBits + 1
	// limbBits is the width of each word in the compact square accumulator.
	limbBits = 64
	// signBit is the index of the IEEE binary64 sign bit.
	signBit = 63
)

// moments stores exact numerators on a common dyadic grid u=2^exponent.
// It represents the arithmetic center and current deviation without rounding either to binary64.
//
// Implementation:
//   - Stage 1: Choose a reversible compact grid or the universal binary64 grid.
//   - Stage 2: With integer anchor A and offsets d_i=X_i-A, accumulate S=sum(d_i).
//   - Stage 3: Set M=P*A+S, D=P*d_last-S, Q=sum((P*d_i-S)^2).
//
// Behavior highlights:
//   - mean=u*M/P, current deviation=u*D/P, std=u*sqrt(Q/(P-DDOF))/P.
//   - Q=0 exactly iff the observations are constant; no raw squared moments are subtracted.
//
// Inputs:
//   - one validated nonempty finite window per reduction.
//
// Returns:
//   - exact numerators in reusable, invocation-local scratch; no input references.
//
// Determinism:
//   - both representations visit observations in input order.
//
// Complexity:
//   - O(P) arithmetic operations per window, bounded scratch for fixed binary64/int widths.
//
// Notes:
//   - big.Int fields must not be shallow-copied after use; their backing storage can alias.
//
// AI-Hints:
//   - mean is a numerator, not a rounded mean; preserve the exponent and denominator.
type moments struct {
	mean, deviation, squares               big.Int             // M, D and Q; kept exact until channel publication.
	exponent                               int                 // Shared dyadic exponent e, so each sample is X_i*2^e.
	compact                                [compactLimit]int64 // Centered offsets for the bounded representation only.
	origin, sample, sum, residual, term, p big.Int             // Wide-grid reduction scratch.
	limb                                   big.Int             // Reusable assembly scratch for the three compact square limbs.
}

// exact reduces a complete window to exact centered numerators, including constants.
// A compact representation is attempted first; rejection changes representation, not mathematics.
//
// Implementation:
//   - Stage 1: Attempt compact reduction only for at most compactLimit observations.
//   - Stage 2: Otherwise use the universal exact lattice and poll both passes.
//
// Inputs:
//   - validated finite, nonempty x and active non-nil ctx.
//
// Returns:
//   - nil on success or ctx.Err(); scratch is private on error.
//
// Determinism:
//   - grid selection follows window length and exact reversible scaling tests.
//
// Complexity:
//   - Time O(P), bounded workspace O(1) for fixed machine domains.
//
// AI-Hints:
//   - do not treat compact rejection as overflow or missing data.
func (m *moments) exact(ctx context.Context, x []float64) error {
	// The compact attempt plus its second pass examine at most 2*compactLimit samples.
	if len(x) <= compactLimit && m.compactReduce(x) {
		return ctx.Err() // Poll after the bounded reduction, before any rounding.
	}
	// The wide path starts with a poll and overwrites all authoritative numerators.
	return m.wideReduce(ctx, x)
}

// compactReduce uses exact int64 offsets and a three-limb square accumulator.
// A reversible power-of-two scaling check excludes any rounded conversion.
//
// Implementation:
//   - Stage 1: Choose an anchor-relative grid from Frexp and admit only reversible integer samples.
//   - Stage 2: Accumulate offsets, then squared centered residuals using exact word operations.
//   - Stage 3: Assemble M, D, Q and the common exponent for the rounding layer.
//
// Inputs:
//   - 1<=len(x)<=compactLimit, all observations finite.
//
// Returns:
//   - true if the grid fits exactly; false requests the wide representation.
//
// Determinism:
//   - the first sample fixes the grid; both passes ascend in input order.
//
// Complexity:
//   - Time O(P), Space O(compactLimit) fixed scratch, independent of history length.
//
// Notes:
//   - |X_i|<2^53 implies |offset|<2^54 and |P*offset|, |S|<2^63.
//     A residual P*d_i-S=sum_j(X_i-X_j) also has magnitude <2^63, regardless of
//     the signs of the two subtracted terms. Q<512*(2^63)^2=2^135, fitting 192 bits.
//
// AI-Hints:
//   - do not raise compactLimit or relax compactBound without re-proving these bounds.
func (m *moments) compactReduce(x []float64) bool {
	// Stage 1: Anchor the binary grid at the first observation's significant-bit scale.
	_, exp := math.Frexp(x[0])
	unit := exp - significandBits
	var origin, sum int64
	for i, value := range x {
		// Scaling by a power of two preserves the represented value when reversible.
		scaled := math.Ldexp(value, -unit)
		// Reject out-of-range, nonintegral or lossy scales before any integer conversion.
		if math.Abs(scaled) >= compactBound || math.Trunc(scaled) != scaled || math.Ldexp(scaled, unit) != value {
			return false
		}
		v := int64(scaled) // The checks above establish exact integrality and signed range.
		if i == 0 {
			origin = v // Define A once; every subsequent offset is relative to this anchor.
		}
		m.compact[i] = v - origin // Strict magnitude bound <2^54.
		sum += m.compact[i]       // At most 512 terms, so every partial sum fits int64.
	}
	// Stage 2: Each centered residual is the numerator of the deviation from the exact mean.
	p := int64(len(x))     // The period is at most compactLimit.
	var lo, mid, hi uint64 // Three limbs represent the unsigned, nonnegative sum Q.
	for _, offset := range m.compact[:len(x)] {
		d := p*offset - sum      // Both intermediate products and the final residual fit int64.
		a := magnitude(d)        // The residual bound excludes MinInt64, so negation is safe.
		h, l := bits.Mul64(a, a) // Exact 128-bit square, without float64 materialization.
		var carry uint64
		lo, carry = bits.Add64(lo, l, 0)       // Add the low square limb and propagate its carry.
		mid, carry = bits.Add64(mid, h, carry) // Accumulate the high square limb plus carry.
		hi += carry                            // Q<2^135 guarantees no overflow of the third limb.
	}
	// Stage 3: Reconstruct the exact center and final observation deviation numerators.
	m.mean.SetInt64(p*origin + sum) // Equivalent to sum_i X_i, bounded by P*compactBound.
	m.deviation.SetInt64(p*m.compact[len(x)-1] - sum)
	// Assemble Q in high-to-low limb order; shifts and additions are exact big.Int operations.
	m.squares.SetUint64(hi)
	m.squares.Lsh(&m.squares, limbBits)
	m.squares.Add(&m.squares, m.limb.SetUint64(mid))
	m.squares.Lsh(&m.squares, limbBits)
	m.squares.Add(&m.squares, m.limb.SetUint64(lo))
	m.exponent = unit // Publish the scale only together with its matching numerators.
	return true
}

// magnitude returns the exact unsigned absolute value of a signed residual.
// Compact reduction proves |v|<2^63, but the conversion is also safe for MinInt64.
//
// Implementation:
//   - Stage 1: Handle MinInt64 without negating it in the signed domain.
//   - Stage 2: Normalize other negative residuals to their positive magnitude.
//   - Stage 3: Convert only a strictly positive signed value; return zero directly.
//
// Behavior highlights:
//   - No bit masking, floating-point conversion or signed overflow is required.
//
// Inputs:
//   - v: signed centered residual numerator on the compact dyadic grid.
//
// Returns:
//   - |v| as uint64, including 2^63 for MinInt64.
//
// Determinism:
//   - Exact integer operations; only the value and sign determine the result.
//
// Complexity:
//   - Time O(1), Space O(1); no heap allocation or arbitrary-width arithmetic.
//
// Notes:
//   - MinInt64 cannot occur under the compact reduction bounds; the explicit case
//     keeps the conversion correct over its entire input type.
//
// AI-Hints:
//   - Preserve the explicit sign check on the converted operand. A sign-bit mask
//     would silently map the magnitude of MinInt64 to zero.
func magnitude(v int64) uint64 {
	if v == math.MinInt64 {
		return uint64(1) << signBit // The magnitude fits uint64, but not int64.
	}
	if v < 0 {
		v = -v // MinInt64 was excluded, so this negation cannot overflow.
	}
	if v > 0 {
		return uint64(v) // The same operand is explicitly within [1, MaxInt64].
	}
	return 0 // A zero residual contributes an exact zero square.
}

// lattice sets z to the exact integer x / 2^-1074, including subnormals.
// It decodes binary64 without multiplying by an unrepresentable float64 scaling factor.
//
// Implementation:
//   - Stage 1: Extract sign, biased exponent and stored fraction.
//   - Stage 2: Restore the implicit normal leading bit and shift to the universal unit.
//   - Stage 3: Apply sign, preserving exact mathematical zero for either signed input zero.
//
// Inputs:
//   - writable integer z and a previously validated finite x.
//
// Returns:
//   - z is overwritten with its exact signed lattice coordinate.
//
// Determinism:
//   - IEEE bit decoding; no arithmetic approximation.
//
// Complexity:
//   - bounded O(1) operations and space (at most 2098 magnitude bits).
//
// AI-Hints:
//   - subnormals have no implicit leading bit and require no normal exponent shift.
func lattice(z *big.Int, x float64) {
	// Stage 1: Extract the IEEE fields directly from the stored representation.
	raw := math.Float64bits(x)
	exp := (raw >> fractionBits) & exponentMask
	mantissa := raw & fractionMask
	// Stage 2: Restore the normal significand; subnormals already use the base grid.
	if exp != 0 {
		mantissa |= 1 << fractionBits
	}
	z.SetUint64(mantissa)
	if exp != 0 {
		// Finite normal biased exponents are 1..2046; shift is therefore 0..2045.
		z.Lsh(z, uint((exp-1)&exponentMask))
	}
	// Stage 3: Apply the sign to the full exact integer magnitude.
	if raw>>signBit != 0 {
		z.Neg(z)
	}
}

// wideReduce uses exact arbitrary-width integers on the full binary64 lattice.
// It handles opposite-sign extremes, subnormals and periods outside compact bounds.
//
// Implementation:
//   - Stage 1: Select the universal unit and accumulate exact anchored offsets.
//   - Stage 2: Revisit the window and accumulate squared centered residuals, never raw moments.
//   - Stage 3: Preserve the last residual as the current deviation numerator and poll context.
//
// Inputs:
//   - active non-nil ctx and validated nonempty finite x.
//
// Returns:
//   - nil on success, otherwise ctx.Err(); private scratch may be incomplete.
//
// Determinism:
//   - both passes ascend in input order; no floating-point reduction order dependence.
//
// Complexity:
//   - Time O(P) bounded-width integer operations; O(1) bounded scratch, whose actual
//     bit lengths depend on the represented magnitudes and Go int width, not a P-element buffer.
//
// Notes:
//   - the widest sample coordinate needs 2098 bits; residuals add at most one sign/difference
//     bit and log2(P) bits, and Q adds twice the residual width plus log2(P).
//
// AI-Hints:
//   - retain exact signed M and Q; rounded mean sign and rounded variance are insufficient.
func (m *moments) wideReduce(ctx context.Context, x []float64) error {
	// Stage 1: The universal grid represents every validated finite binary64 value exactly.
	m.exponent = binary64Unit
	m.p.SetInt64(int64(len(x))) // len is nonnegative and fits int64 on supported Go targets.
	lattice(&m.origin, x[0])    // Decode the first sample as A, without retaining input memory.
	m.sum.SetInt64(0)           // Reset only this window's accumulation, retaining integer capacity.
	for i, value := range x {
		// Long windows must remain cancelable within each reduction pass.
		if i%pollStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		lattice(&m.sample, value)            // Decode X_i exactly on the shared grid.
		m.residual.Sub(&m.sample, &m.origin) // Form d_i=X_i-A, not x_i-roundedMean.
		m.sum.Add(&m.sum, &m.residual)       // Accumulate S, the exact offset sum.
	}
	m.mean.Mul(&m.origin, &m.p).Add(&m.mean, &m.sum) // M=P*A+S.
	// Stage 2: Recenter every sample against S/P and retain the exact squared numerator.
	m.squares.SetInt64(0)
	for i, value := range x {
		if i%pollStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		lattice(&m.sample, value)
		// Multiply before subtracting S; avoid a division by P that could round the residual.
		m.residual.Sub(&m.sample, &m.origin).Mul(&m.residual, &m.p).Sub(&m.residual, &m.sum)
		m.term.Mul(&m.residual, &m.residual) // Exact centered square, nonnegative.
		m.squares.Add(&m.squares, &m.term)   // Q=sum of centered squares, without raw-moment subtraction.
	}
	// Stage 3: Ascending traversal leaves the current observation's numerator in residual.
	m.deviation.Set(&m.residual)
	return ctx.Err() // Observe cancellation after the final block, before rounding starts.
}
