// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic evaluates verified immutable plateaus and strict gaps.
// This file owns the one-rounding prediction kernel, not admission or model fitting.
package isotonic

import (
	"math/big"
	"sort"
)

// frequency returns the correctly rounded quotient of exact integer statistics.
// Inputs: a verified block, 0<=Positives<=Total<=2^53 and Total>0.
// Returns: finite probability in [0,1]; no rational allocation is required.
// Complexity: O(1) time and space. Do not use this for PAVA comparisons.
func frequency(b Block) float64 {
	// Every integer operand is exactly representable; only the quotient rounds.
	return float64(b.Positives) / float64(b.Total)
}

// linear evaluates a strict gap without binary64 subtraction or intermediate rounding.
// The nearest plateau endpoints, not their centers, define its interpolation coordinate.
//
// Implementation:
//   - Decode all three finite score coordinates into exact binary rational values.
//   - Compute t=(s-l.High)/(r.Low-l.High) and both exact block frequencies.
//   - Evaluate qL+t*(qR-qL) and round once to binary64.
//
// Inputs: verified adjacent blocks with l.High<s<r.Low, positive totals.
// Returns: finite probability between the exact endpoint frequencies, rounded nearest.
// Determinism: exact rational operations followed by one Rat.Float64 conversion.
// Complexity: bounded wide-integer work and storage independent of B; not scalar FP cost.
// Notes: all mutable big-number scratch is local to the call.
// AI-Hints: never narrow uint64 counts to int64 or compute a float64 gap width first.
func linear(s float64, l, r Block) float64 {
	var x, lo, hi, t, width, ql, qr, delta big.Rat
	// Finite binary64 coordinates have exact rational representations, even subnormals.
	x.SetFloat64(s)
	lo.SetFloat64(l.High)
	hi.SetFloat64(r.Low)
	// The strict gap proves width>0. Rational subtraction cannot overflow at +/-MaxFloat64.
	t.Sub(&x, &lo)
	width.Sub(&hi, &lo)
	t.Quo(&t, &width)

	// Import unsigned counts without a narrowing signed conversion. SetFrac copies its operands.
	var numerator, denominator big.Int
	numerator.SetUint64(l.Positives)
	denominator.SetUint64(l.Total)
	ql.SetFrac(&numerator, &denominator)
	numerator.SetUint64(r.Positives)
	denominator.SetUint64(r.Total)
	qr.SetFrac(&numerator, &denominator)

	// The exact convex combination is in [0,1]; no clipping or intermediate rounding.
	delta.Sub(&qr, &ql)
	delta.Mul(&delta, &t)
	ql.Add(&ql, &delta)
	q, _ := ql.Float64() // The exactness flag is not an error; rounding is the public contract.
	return q
}

// predict searches verified inclusive high endpoints, then distinguishes gaps and plateaus.
// Inputs: nonempty strictly ordered blocks, finite score and already admitted policies.
// Returns: detached probability and indices, or nil with ErrOutOfRange under Reject.
// Determinism: first high endpoint not less than the score; no interpolation on a plateau.
// Complexity: O(log B) search, O(1) space relative to B plus bounded rational gap work.
func predict(bs []Block, s float64, m Interpolation, b Boundary) (*PredictionResult, error) {
	last := len(bs) - 1
	// Boundary admission occurs before binary search, excluding missing neighbors.
	if s < bs[0].Low || s > bs[last].High {
		if b == Reject {
			return nil, ErrOutOfRange
		}
		// Clamp uses the nearest endpoint frequency, never a slope extension.
		i := 0
		if s > bs[last].High {
			i = last
		}
		return &PredictionResult{Probability: frequency(bs[i]), LowerBlock: i, UpperBlock: i, Outside: true}, nil
	}

	// Monotone High endpoints and the range check guarantee i<len(bs).
	i := sort.Search(len(bs), func(i int) bool { return bs[i].High >= s })
	if s >= bs[i].Low {
		// Both ends of a plateau belong to it, including unobserved interior coordinates.
		return &PredictionResult{Probability: frequency(bs[i]), LowerBlock: i, UpperBlock: i}, nil
	}
	// A strict gap implies i>0: the domain check excluded scores below the first Low.
	// Select the requested continuation without rounding unused endpoint frequencies.
	var q float64
	if m == Linear {
		q = linear(s, bs[i-1], bs[i])
	} else {
		q = frequency(bs[i-1])
	}
	return &PredictionResult{Probability: q, LowerBlock: i - 1, UpperBlock: i}, nil
}
