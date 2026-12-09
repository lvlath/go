// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino executes the canonical full-count lower-moment calculation.
// This file owns the input scan, analytical classification and exact output finalization.
package sortino

import (
	"context"
	"math/big"
)

// compute scans once, classifies exact undefined states, then rounds both
// requested outputs. No arithmetic range failure is possible before the scan ends.
//
// Implementation:
//   - Stage 1: poll cancellation and validate every aligned pair before accumulating its moments.
//   - Stage 2: set the full count and classify exact zero length or zero downside.
//   - Stage 3: round the signed exact ratio A/sqrt(n*B), then independently scale if requested.
//
// Behavior highlights:
//   - The common dyadic scale cancels; the denominator uses n, not the number of losses.
//   - All input values are examined before any output range failure or undefined status.
//   - A representable zero with positive B is valid, even if rounded from a nonzero ratio.
//
// Inputs:
//   - ctx: active admitted context; returns and target: equal-length read-only fractions.
//   - opts: already validated finite nonnegative K.
//
// Returns:
//   - Detached scalar summary for a defined or undefined batch; the facade still polls before publication.
//   - Nil result on any observed error, including failure of only the annualized output.
//
// Errors:
//   - ctx.Err() during the scan, ErrNonFinite on an invalid pair, ErrOverflow on exact output range failure.
//
// Determinism:
//   - Ascending index scan, return before target; exact moments are paired-permutation invariant.
//   - Each coefficient is rounded directly to binary64, nearest-even.
//
// Complexity:
//   - Time O(n) bounded-width arithmetic operations; Space O(1) on fixed binary64/int widths.
//   - No stored excess array; final root operations have bounded but operand-dependent cost.
//
// Notes:
//   - This private kernel assumes validate has checked context, K and slice lengths.
//
// AI-Hints:
//   - Do not compute or round mean and downside separately, skip trailing input checks,
//     or return a partially valid score when a requested annualization overflows.
func compute(ctx context.Context, returns, target []float64, opts Options) (*Result, error) {
	// Stage 1: keep all exact integer state local to this batch.
	var m moments
	for i, value := range returns {
		// Bound cancellation polling latency by observation count, including index zero.
		if i%cancellationStride == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Reject nonfinite encodings before the exact decoder can interpret their bits.
		if err := validatePair(i, value, target[i]); err != nil {
			return nil, err
		}
		m.add(value, target[i]) // Update both exact moments only after pair admission.
	}
	// Stage 2: full sample size includes all equal and positive excess observations.
	n := len(returns)
	result := &Result{Count: n} // Unavailable fields start at canonical +0 and false.
	if n == 0 {                 // No observation, not a zero-risk measurement.
		result.Reason = ReasonInsufficient
		return result, nil
	}
	if m.lowerSquares.Sign() == 0 { // Exact zero means no strictly negative excess.
		result.Reason = ReasonZeroDownside
		return result, nil
	}
	// Stage 3: the common dyadic scale cancels in A/sqrt(n*B). Square the ratio
	// so the exact final rounding needs only integer arithmetic.
	var numerator, denominator, count big.Int
	numerator.Mul(&m.sum, &m.sum)            // A^2 is nonnegative regardless of the eventual sign.
	count.SetInt64(int64(n))                 // len is a nonnegative machine int, always representable in int64.
	denominator.Mul(&m.lowerSquares, &count) // n*B is strictly positive after classification.
	negative := m.sum.Sign() < 0             // Restore the original numerator sign after taking the root.
	value, err := roundRootRatio(&numerator, &denominator, negative)
	if err != nil {
		return nil, err
	}
	result.Value, result.Valid = value, true // Defined zero is still valid.
	if opts.PeriodsPerYear > 0 {             // Either signed zero leaves annual fields unavailable.
		var factor big.Int
		setUnits(&factor, opts.PeriodsPerYear) // K = factor * 2^-1074 exactly.
		// Multiply the exact squared ratio by K, not the rounded Value by sqrt(K).
		numerator.Mul(&numerator, &factor)           // Exact squared ratio multiplied by the integer part of K.
		denominator.Lsh(&denominator, -binary64Unit) // Account for the dyadic scale of K.
		annualized, roundErr := roundRootRatio(&numerator, &denominator, negative)
		if roundErr != nil {
			return nil, roundErr // Never expose the previously computed base score on error.
		}
		result.Annualized, result.AnnualizedValid = annualized, true
	}
	return result, nil // Compute owns the final cancellation check and publication.
}
