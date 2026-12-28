// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs implements checked binary64 arithmetic and exact range fallback.
// This boundary separates representability errors from line-search exhaustion.
package lbfgs

import (
	"context"
	"math"
	"math/big"
)

// finite classifies the binary64 numerical domain without altering its values.
// Subnormals and both signs of zero are finite; NaN and either infinity are not.
// Inputs: any binary64 value, including nonfinite values.
// Returns: true exactly for finite values; no normalization or allocation.
// Complexity: O(1) time and space.
func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// productHazard identifies a product that has lost its range information.
// A nonzero exact product rounded to zero must be distinguished from an exact zero.
// Inputs: finite a and b, and their explicitly rounded product p.
// Returns: true for overflow or complete underflow, not for ordinary subnormal rounding.
// Complexity: O(1) time and space.
func productHazard(a, b, p float64) bool {
	return !finite(p) || (p == 0 && a != 0 && b != 0)
}

// roundedRat rounds an exact finite-input expression once to nearest, ties-to-even.
// A sign-sensitive consumer cannot use a rounded zero for a nonzero exact value.
// Inputs: r owns the exact rational expression; strict requires a representable nonzero sign.
// Returns: finite binary64 value, or ErrNumeric for overflow/strict complete underflow.
// Complexity: variable precision in the numerator and denominator; no vector allocation.
// AI-Hints: never convert intermediate rational products to float64 separately.
func roundedRat(r *big.Rat, strict bool) (float64, error) {
	// Float64 performs the sole final rounding of the exact expression.
	v, _ := r.Float64()
	// The exact sign still exists here, even if the rounded binary64 value is zero.
	if !finite(v) || (strict && v == 0 && r.Sign() != 0) {
		return 0, ErrNumeric
	}
	return v, nil
}

// exactDot restarts the complete expression using the original binary64 operands.
// Products and cancellation remain exact until the final rounding boundary.
//
// Implementation:
//   - Stage 1: reuse rational temporaries and convert each original binary64 operand exactly.
//   - Stage 2: form exact products and accumulate in coordinate order with cancellation polls.
//   - Stage 3: round the complete sum once, enforcing the consumer's sign policy.
//
// Behavior highlights:
//   - No intermediate binary64 range restriction is imposed on exact products or sums.
//
// Inputs:
//   - ctx: active context; a,b: admitted equal-length finite vectors.
//   - strict: protects sign-sensitive consumers from a nonzero sum rounded to zero.
//
// Returns:
//   - Finite dot product or error. No operand is mutated.
//
// Errors:
//   - ErrNumeric for final range or required-sign failure; ctx.Err() on cancellation.
//
// Determinism:
//   - Exact sum in increasing index order, then one RN-even binary64 conversion.
//
// Complexity:
//   - O(d) rational operations; for binary64 inputs, product exponents and
//     significands are bounded, and the sum needs at most an additional O(log d) bits.
//
// Notes:
//   - Rational arithmetic allocates independently of the ordinary vector payload.
//
// AI-Hints:
//   - Do not initialize the exact sum with the ordinary accumulator: it may have
//     lost a nonzero product before the fallback was requested.
func exactDot(ctx context.Context, a, b []float64, strict bool) (float64, error) {
	// Keep four reusable rational objects instead of retaining every product.
	var sum, x, y, term big.Rat
	for i, v := range a {
		// Exact arithmetic must preserve the same cooperative cancellation boundary.
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		// SetFloat64 converts the actual binary64 value, not its decimal rendering.
		x.SetFloat64(v)
		y.SetFloat64(b[i])
		// Preserve even products larger than MaxFloat64 and smaller than a subnormal.
		term.Mul(&x, &y)
		// Add without an intermediate binary64 rounding or loss of cancellation.
		sum.Add(&sum, &term)
	}
	// Publish only the rounded complete reduction, never an intermediate product.
	return roundedRat(&sum, strict)
}

// dot computes a compensated coordinate-order binary64 scalar product.
// It restarts with exact rationals when an intermediate loses its numeric range.
//
// Implementation:
//   - Stage 1: explicitly round each product and detect overflow/complete underflow.
//   - Stage 2: accumulate with Neumaier compensation, checking both accumulators.
//   - Stage 3: check the final sum; resolve a possibly lost strict zero exactly.
//
// Behavior highlights:
//   - Ordinary compensation reduces addition error, but does not promise an exactly rounded dot.
//   - The fallback uses the exact original operands and only one final RN-even rounding.
//
// Inputs:
//   - ctx: admitted active context; a,b: equal-length, finite internal vectors.
//   - strict: true for directional signs and divisors; false for rounded curvature/recursion terms.
//
// Returns:
//   - float64: the finite computed reduction, including a permitted exact or rounded zero.
//
// Errors:
//   - ErrNumeric: final value is nonfinite or a required nonzero sign rounds to zero.
//   - ctx.Err(): observed cancellation in either reduction path.
//
// Determinism:
//   - Increasing coordinate index, with the larger absolute addend chosen first in compensation.
//
// Complexity:
//   - Ordinary Time O(d), Space O(1); fallback uses O(d) variable-precision operations.
//
// AI-Hints:
//   - A compensation term cannot repair a product that is already infinite.
//   - Restart the entire expression, not just the offending suffix, on a range hazard.
func dot(ctx context.Context, a, b []float64, strict bool) (float64, error) {
	// sum holds the primary reduction; comp tracks addition residuals.
	var sum, comp float64
	// Remember whether a final strict zero could conceal cancellation of nonzero products.
	nonzero := false
	for i, v := range a {
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		// Explicit conversion prohibits a fused product-and-sum with different rounding.
		p := float64(v * b[i])
		if productHazard(v, b[i], p) {
			return exactDot(ctx, a, b, strict)
		}
		nonzero = nonzero || p != 0
		// Round the primary addition before deriving its compensation residual.
		next := float64(sum + p)
		if !finite(next) {
			return exactDot(ctx, a, b, strict)
		}
		// Neumaier's larger-addend case avoids losing the old sum when p dominates it.
		if math.Abs(sum) >= math.Abs(p) {
			comp = float64(comp + float64(float64(sum-next)+p))
		} else {
			comp = float64(comp + float64(float64(p-next)+sum))
		}
		// A compensation accumulator may itself overflow before later cancellation.
		if !finite(comp) {
			return exactDot(ctx, a, b, strict)
		}
		// Advance the primary accumulator only after recovering the local residual.
		sum = next
	}
	// Fold the compensation into the ordinary computed result.
	result := float64(sum + comp)
	// A strict zero from nonzero products must be checked against the exact expression.
	if !finite(result) || (strict && result == 0 && nonzero) {
		return exactDot(ctx, a, b, strict)
	}
	return result, nil
}

// affine computes base+a*b with the ordinary two-operation rounding policy.
// A one-round rational fallback preserves range lost in the product or addition.
//
// Implementation:
//   - Stage 1: explicitly round the multiplication, then the addition.
//   - Stage 2: if either operation loses range, reconstruct the full expression exactly.
//   - Stage 3: return the finite result or report final representability failure.
//
// Inputs:
//   - base,a,b: finite binary64 values, used for trial coordinates and vector updates.
//
// Returns:
//   - Finite rounded value, including zero, or ErrNumeric for invalid final range.
//
// Determinism:
//   - Ordinary two-operation rounding; exact fallback rounds only the full expression.
//
// Complexity:
//   - Ordinary Time O(1), Space O(1); bounded scalar rational work on a hazard.
//
// AI-Hints:
//   - Neither always using FMA nor rejecting an overflowing product is equivalent.
//   - Use the same arithmetic to reconstruct endpoint coordinates during cache comparison.
func affine(base, a, b float64) (float64, error) {
	// Preserve the ordinary multiplication boundary explicitly.
	p := float64(a * b)
	v := float64(base + p)
	// An ordinary finite result is admissible only when the product retained its range.
	if !productHazard(a, b, p) && finite(v) {
		return v, nil
	}
	// Reconstruct all three original operands; the rounded p may contain no useful sign.
	var x, y, z big.Rat
	x.SetFloat64(a)
	y.SetFloat64(b)
	z.SetFloat64(base)
	// A wide product may cancel against base, so reject only the final expression.
	x.Mul(&x, &y)
	x.Add(&x, &z)
	return roundedRat(&x, false)
}

// armijoBound evaluates base+c*a*d0 in the declared left-associated factor order.
// The complete expression is reconstructed exactly on a product/addition range hazard.
//
// Implementation:
//   - Stage 1: round c*a, then its product with d0, then add base.
//   - Stage 2: detect loss of range at either product or the final sum.
//   - Stage 3: on a hazard, reconstruct all four operands and round the final bound once.
//
// Inputs:
//   - base: finite origin objective; c: 0<c<1; a: positive step; d0: finite negative derivative.
//
// Returns:
//   - Finite sufficient-decrease bound, or ErrNumeric for unrepresentable final range.
//
// Determinism:
//   - Fixed left-associated factor order in ordinary arithmetic; exact range fallback.
//
// Complexity:
//   - Ordinary Time O(1), Space O(1); bounded scalar rational work on a hazard.
//
// AI-Hints:
//   - c*a can round to zero even when c*a*d0 would affect the acceptance test.
//   - Do not compute the condition from an estimated quadratic decrease.
func armijoBound(base, c, a, d0 float64) (float64, error) {
	// Check both product stages; retaining only the final term is insufficient.
	ca := float64(c * a)
	term := float64(ca * d0)
	v := float64(base + term)
	if !productHazard(c, a, ca) && !productHazard(ca, d0, term) && finite(v) {
		return v, nil
	}
	// All four operands are required to recover a term lost in either product.
	var x, y, z, w big.Rat
	x.SetFloat64(c)
	y.SetFloat64(a)
	z.SetFloat64(d0)
	w.SetFloat64(base)
	// Exact product chain, then exact sum with the origin objective value.
	x.Mul(&x, &y)
	x.Mul(&x, &z)
	x.Add(&x, &w)
	// Zero is a legitimate rounded bound, not a denominator or a descent sign.
	return roundedRat(&x, false)
}

// checkedProduct computes a finite explicitly rounded recursion scalar.
// Unlike a positive divisor, alpha, beta and scaled coordinates may round to zero.
// Inputs: finite binary64 factors. Returns: their explicitly rounded product.
// Errors: ErrNumeric for nonfinite product. Complexity: O(1) time and space.
// AI-Hints: keep this distinct from affine; there is no pending addend here
// that could cancel a wide intermediate product.
func checkedProduct(a, b float64) (float64, error) {
	// There is no pending addend that could recover an overflowing product.
	v := float64(a * b)
	if !finite(v) {
		return 0, ErrNumeric
	}
	return v, nil
}

// checkedDifference computes a finite rounded coordinate or recursion difference.
// Opposite-sign finite operands need not have a representable difference.
// Inputs: finite binary64 operands; either sign is admitted.
// Returns: the rounded difference, including zero; never saturates to a finite cap.
// Errors: ErrNumeric if the result is nonfinite. Complexity: O(1) time and space.
func checkedDifference(a, b float64) (float64, error) {
	// Use the actual accepted endpoints, rather than an unrounded step displacement.
	v := float64(a - b)
	if !finite(v) {
		return 0, ErrNumeric
	}
	return v, nil
}

// positiveQuotient forms a strictly positive finite history scale or reciprocal.
// Neither underflow to zero nor overflow to infinity is an admissible scale.
// Inputs: positive numerator and denominator established by curvature admission.
// Returns: strictly positive finite binary64 quotient.
// Errors: ErrNumeric for a nonpositive or nonfinite rounded quotient.
// Complexity: O(1) time and space.
// AI-Hints: do not floor gamma or rho to an epsilon. It changes the inverse scale
// and can hide an inadmissible correction, even on the last accepted step.
func positiveQuotient(a, b float64) (float64, error) {
	// A positive real quotient must remain positive and finite in the stored binary64 scale.
	v := float64(a / b)
	if !finite(v) || v <= 0 {
		return 0, ErrNumeric
	}
	return v, nil
}

// copyVector transfers coordinates in order between admitted equal-length buffers.
// Cancellation may leave private scratch partially written; no failed run publishes it.
// Inputs: disjoint solver-owned destination and read-only source, active ctx.
// Returns: nil or observed ctx.Err(). Complexity: O(d) time, O(1) extra space.
func copyVector(ctx context.Context, dst, src []float64) error {
	for i, v := range src {
		// Poll before touching each fixed-size block of coordinates.
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Preserve the original binary64 bits, including signed zeros and subnormals.
		dst[i] = v
	}
	return nil
}
