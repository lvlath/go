// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe implements the single-pass batch kernel and analytical status selection.
// The facade owns the final publication check; this file never publishes partial results.
package sharpe

import (
	"context"
	"math/big"
)

// compute builds the exact centered moments and finalizes all requested outputs.
// The boundary has already admitted context, options and shape; all pairs are checked here.
//
// Implementation:
//   - Stage 1: scan pairs, poll cancellation and reject nonfinite inputs before accumulation.
//   - Stage 2: classify insufficient or exact zero variance before any root or division.
//   - Stage 3: round the signed per-period ratio, then independently round optional K-scaled output.
//
// Behavior highlights: one pass, no rounded excess, no partial artifact on numerical failure.
// Inputs: validated ctx, equal-length caller-owned r/rf fractions and validated options o.
// Returns: candidate summary for the facade's final context check, or nil/error.
// Errors: ctx.Err(), ErrNonFinite or ErrOverflow; the first observed failure wins.
// Determinism: pairs are read in ascending index order, exact moments are order-independent.
// Complexity: Time O(n) bounded-width arithmetic, Space O(1) on a fixed platform.
// Notes: the caller must keep input slices stable; no references survive the call.
// AI-Hints: do not bypass finite validation for short or constant rows; do not reuse rounded Value for annualization.
func compute(ctx context.Context, r, rf []float64, o Options) (*Result, error) {
	var m moments // Reuse exact integer scratch instead of materializing excess history.
	for i, x := range r {
		if i%cancellationStride == 0 { // Poll at index zero and every stride thereafter.
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		if !finite(x) || !finite(rf[i]) { // Both inputs must be valid before decoding their bits.
			return nil, ErrNonFinite
		}
		m.add(i, x, rf[i]) // Exact dyadic subtraction and centered accumulation.
	}
	result := &Result{Count: len(r)}  // Unavailable payloads and flags start at canonical zero.
	if len(r) < minimumObservations { // Applies even for the population denominator.
		result.Reason = ReasonInsufficient
		return result, nil
	}
	q, sign := m.ratioSquared(len(r), o.DDOF) // Compute exact squared ratio and its independent sign.
	if q == nil {                             // Only exact zero central sum of squares reaches this branch.
		result.Reason = ReasonZeroVariance
		return result, nil
	}
	v, err := roundedRoot(q, sign) // Round the base result once, after strict range admission.
	if err != nil {
		return nil, err
	}
	result.Value = v
	result.Valid = true // A representable zero is a genuine defined value here.
	if o.PeriodsPerYear > 0 {
		// Scale the exact squared ratio, not the binary64 Value or a rounded sqrt(K).
		q.Mul(q, new(big.Rat).SetFloat64(o.PeriodsPerYear))
		a, err := roundedRoot(q, sign)
		if err != nil {
			return nil, err // Base success does not authorize a partial annualized result.
		}
		result.Annualized = a
		result.AnnualizedValid = true
	}
	return result, nil // The facade still checks context before handing it to the caller.
}
