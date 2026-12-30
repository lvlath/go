// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal computes the nonnegative calibration order statistic.
// This file owns exact rank arithmetic, one-sided scores, private ordering and tie diagnostics.
package conformal

import (
	"context"
	"sort"
)

// rank computes ceil((n+1)*(Den-Num)/Den) for an already admitted count and fraction.
// The integer quotient/remainder is exact, including unreduced fractions and the unavailable rank.
// Inputs must satisfy 1<=n<=MaxRowsLimit and 0<Num<Den. Time O(1), Space O(1).
func rank(n int, a Fraction) int {
	// n+1 <= 2^31-1 and Den-Num <= 2^32-2, so the product is strictly below 2^63.
	// Convert before adding and multiplying; a signed int need not hold the product.
	z := (uint64(n) + 1) * uint64(a.Den-a.Num)
	d := uint64(a.Den)
	// Quotient plus a nonzero-remainder indicator implements ceiling without overflow.
	k := z / d
	if z%d != 0 {
		k++
	}
	// k is in [1,n+1], hence representable even on a 32-bit Go target.
	return int(k)
}

// score evaluates max(0, lower-target, target-upper) on one fully validated example.
// Only the violated side is evaluated; an interior or touching target yields canonical positive zero.
// Positive distances are rounded outward through the shared arithmetic kernel. O(1) time/space.
func score(r Example) (float64, error) {
	// Below the interval, only lower-target can be positive; do not evaluate target-upper.
	if r.Target < r.Base.Lower {
		return outward(r.Base.Lower, -r.Target, true)
	}
	// Above the interval, only target-upper can be positive; do not evaluate lower-target.
	if r.Target > r.Base.Upper {
		return outward(r.Target, -r.Base.Upper, true)
	}
	// Both boundaries are included. Negative signed-CQR scores would shrink the base.
	return 0, nil
}

// fit builds a complete Calibration after the facade has admitted the plan, budget and rows.
// The only working array holds scores; neither forecast rows nor targets are reordered or retained.
// Implementation: compute rank/scores, sort once, count ties, publish value-only model.
// Errors: indexed ErrNumeric or ctx.Err; no partial result. Time O(n log n), Space O(n).
func fit(ctx context.Context, rows []Example, p Plan) (*FitResult, error) {
	// Stage 1: check the phase boundary before allocating the validated payload.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n := len(rows)
	k := rank(n, p.Alpha)
	scores := make([]float64, n)
	// Stage 2: score all rows, even when k=n+1; numerical errors still matter.
	for i, r := range rows {
		if err := poll(ctx, i); err != nil {
			return nil, err
		}
		s, err := score(r)
		if err != nil {
			return nil, rowError(i, err)
		}
		scores[i] = s
	}
	// Stage 3: sort the private score copy. The standard sort cannot observe context.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sort.Float64s(scores)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Stage 4: distinguish the unavailable rank from the largest finite score.
	result := &FitResult{Count: n, Rank: k, Finite: k <= n, Below: n}
	if result.Finite {
		// The rank is one-based; the score buffer is zero-based.
		result.Radius = scores[k-1]
		result.Below = 0
		// Count all strict predecessors and all equal scores, including repeated zero.
		for i, s := range scores {
			if err := poll(ctx, i); err != nil {
				return nil, err
			}
			if s < result.Radius {
				result.Below++
			} else if s == result.Radius {
				result.Equal++
			}
		}
	}
	// Stage 5: detach model fields by value; public diagnostics are not model storage.
	result.Model = Calibration{
		valid: true, count: n, rank: k, limit: p.MaxRows,
		radius: result.Radius, alpha: p.Alpha,
	}
	// Cancellation before this commit invalidates the whole pending artifact.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil
}
