// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv publishes independent nearest-even variation statistics.
// This file owns exact rational publication and the certified square-root search.
package rv

import (
	"context"
	"math"
	"math/big"
)

// publisher owns the bounded scratch for all four independent publications.
// A, B and the positive difference share exact dyadic numerators, not rounded fields.
type publisher struct {
	den, reduced, b, j big.Int
	c                  big.Int // Exact fixed coefficient numerator, initialized at first readiness.
	ratio              big.Rat
	root               rootScratch
}

// roundDyadic rounds nonnegative numerator*2^-scale once to binary64.
// Cancelling powers of two first avoids unnecessarily wide rational operands.
// Implementation: remove shared factors of two, form the exact rational, round.
// Inputs: numerator is read-only and scale is nonnegative; scratch is private.
// Returns: nearest-even binary64, including +0 and possible +Inf.
// Complexity: bounded wide rational conversion; no retained per-row storage.
// AI-Hints: stripping low zero bits is exact; stripping nonzero bits is not.
func (s *publisher) roundDyadic(numerator *big.Int, scale uint) float64 {
	// Zero has no meaningful trailing-zero count and needs no rational conversion.
	if numerator.Sign() == 0 {
		return 0
	}
	// Remove only common factors of two; this does not discard any nonzero bits.
	shift := min(numerator.TrailingZeroBits(), scale)
	s.reduced.Rsh(numerator, shift)
	// Rebuild the denominator in private scratch at the reduced dyadic scale.
	s.den.SetUint64(1)
	s.den.Lsh(&s.den, scale-shift)
	// SetFrac owns the exact ratio; Float64 performs the only numeric rounding.
	s.ratio.SetFrac(&s.reduced, &s.den)
	value, _ := s.ratio.Float64()
	return value
}

// publish rounds the four exact outputs in the required publication order.
// The row is private until the complete call succeeds; no partial point escapes.
// Implementation:
//   - Round A and reject infinity before attempting the root.
//   - Find the nearest-even square root using exact integer comparisons.
//   - Multiply C by the exact binary64 coefficient once; align A to that scale.
//   - Round B, then the positive part of the exact difference independently.
//
// Behavior highlights: B may exceed A; finite A proves finite root and excess.
// Inputs: ctx, exact active window, private point and original zero-based index.
// Returns: error or four finite nonnegative fields on the private point.
// Errors: ErrOverflow for Variance or Bipower; context error during root search.
// Determinism: A, root, B, J order and nearest-even rounding.
// Complexity: bounded rational arithmetic and at most 52 candidate bisections plus one midpoint comparison.
// Notes: the fixed coefficient numerator is initialized once per invocation at first readiness.
// AI-Hints: neither the root nor J may be reconstructed from rounded fields.
func (s *publisher) publish(ctx context.Context, w *exactWindow, p *Point, i int) error {
	p.Variance = s.roundDyadic(&w.a, productScale)
	if math.IsInf(p.Variance, 1) {
		return rowError(i, fieldVariance, ErrOverflow)
	}
	// A finite rounded variance implies a finite square root. The root still
	// consumes exact A because variance may have rounded all the way to zero.
	var err error
	p.Volatility, err = s.root.round(ctx, &w.a)
	if err != nil {
		return err
	}
	// The compile-time numerator equals the specified dyadic coefficient times
	// 2^49 exactly. No runtime signed-to-unsigned exponent conversion is needed.
	if s.c.Sign() == 0 {
		s.c.SetUint64(coefficientNumerator)
	}
	// B and the shifted A share the fixed denominator 2^(2148+49).
	// Multiplication happens once, after the complete adjacent-product sum.
	const publicationScale = productScale + coefficientScale
	s.b.Mul(&w.c, &s.c)
	p.Bipower = s.roundDyadic(&s.b, publicationScale)
	if math.IsInf(p.Bipower, 1) {
		return rowError(i, fieldBipower, ErrOverflow)
	}
	// Subtract the exact scaled numerator; clamp only the excess, never B.
	s.j.Lsh(&w.a, coefficientScale)
	s.j.Sub(&s.j, &s.b)
	if s.j.Sign() > 0 {
		p.PositiveExcess = s.roundDyadic(&s.j, publicationScale)
	}
	// Because 0 <= J <= A, successful finite A also proves finite rounded J.
	return nil
}

// rootScratch retains local exact comparison operands across ready rows.
// Candidate squares use short significands; the midpoint uses full integers.
type rootScratch struct {
	candidate           productScratch
	x, y, square, fourA big.Int
}

// rootBracket returns adjacent power-of-two bounds in ordered binary64 bits.
// A positive integer N in product units has sqrt(A) in [2^e,2^(e+1)),
// where e = floor((BitLen(N)-1)/2) - returnUnitScale.
//
// Implementation:
//   - Derive the signed binary exponent from the exact integer bit length.
//   - Construct both exact powers of two with math.Ldexp(1, exponent).
//   - Encode the endpoints as monotone positive binary64 bit patterns.
//
// Behavior highlights:
//   - Covers subnormal and normal binades without signed-to-unsigned casts.
//   - Since N>=1, e>=-1074. Finite rounded variance implies e<=511;
//     therefore both endpoints are finite, nonzero and exactly representable.
//
// Inputs: a is positive, in units of 2^-2148, after finite variance publication.
// Returns: lo and hi encode values whose exact squares bracket A; hi-lo<=2^52.
// Determinism: the exact integer bit length fixes the binade; no approximate root seed.
// Complexity: O(1) time and space under the fixed binary64 and accumulator bounds.
// Notes: math.Ldexp is used only for exact representable powers of two.
// AI-Hints: do not derive a binade from rounded Variance, which may be zero.
func rootBracket(a *big.Int) (lo, hi uint64) {
	// BitLen is positive here. Subtracting the minimum-return scale converts
	// the integer root order into the ordinary binary64 value exponent.
	exponent := (a.BitLen()-1)/2 - returnUnitScale
	// All powers of two in this proven exponent range are represented exactly,
	// including subnormals. Float64bits avoids reconstructing exponent codes.
	lo = math.Float64bits(math.Ldexp(1, exponent))
	hi = math.Float64bits(math.Ldexp(1, exponent+1))
	return lo, hi
}

// round computes the correctly rounded square root of exact A in 2^-2148 units.
// It never derives a root from a rounded variance or approximate float seed.
// Implementation:
//   - Poll context, handle exact zero, and bracket the root from integer bit length.
//   - Bisect ordered binary64 codes using exact squared-candidate comparisons.
//   - Compare four times A to the exact square of the sum of the two neighbors.
//   - Resolve an exact midpoint by the low bit of the lower candidate.
//
// Behavior highlights: subnormal roots survive even if published A is zero.
// Inputs: active context and a nonnegative exact A with finite variance publication.
// Returns: nearest-even finite nonnegative binary64, or zero and context error.
// Errors: ctx.Err at entry or a comparison checkpoint.
// Determinism: integer comparisons and even midpoint ties.
// Complexity: at most 52 bisections (within the 63-step bound), bounded scratch.
// Notes: cancellation is checked before the search and at most every 16 comparisons.
// AI-Hints: use the square of the midpoint, not the midpoint of the squares.
func (s *rootScratch) round(ctx context.Context, a *big.Int) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if a.Sign() == 0 {
		return 0, nil
	}
	// Bracket from the exact bit length after the zero fast path.
	lo, hi := rootBracket(a)
	// Maintain a feasible lower code and an infeasible upper code until adjacent.
	for step := 0; hi-lo > 1; step++ {
		if step%rootPoll == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		// Midpoint in ordered codes cannot overflow because it is between lo and hi.
		mid := lo + (hi-lo)/2
		candidate := math.Float64frombits(mid)
		// An exact feasible square moves the lower bound; otherwise lower the upper bound.
		if s.candidate.set(candidate, candidate).Cmp(a) <= 0 {
			lo = mid
		} else {
			hi = mid
		}
	}
	// The midpoint can lie halfway between integer units, so compare 4*A with
	// (lo+hi)^2 instead of rounding the midpoint to a representable return.
	magnitude(&s.x, math.Float64frombits(lo))
	magnitude(&s.y, math.Float64frombits(hi))
	s.x.Add(&s.x, &s.y)
	s.square.Mul(&s.x, &s.x)
	s.fourA.Lsh(a, midpointScale)
	// On an exact midpoint, the even low code wins; otherwise choose the nearer root.
	cmp := s.fourA.Cmp(&s.square)
	if cmp > 0 || (cmp == 0 && lo&1 != 0) {
		lo = hi
	}
	return math.Float64frombits(lo), nil
}
