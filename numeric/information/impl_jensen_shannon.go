// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information computes stable per-bin Jensen-Shannon contributions.
// This file implements the single numerical path and atomic compensated reduction.
package information

import (
	"context"
	"fmt"
	"math"
)

// contribution evaluates one discrete bin in nats without entropy subtraction.
// The exact cross-product comparison preserves the signal of nearly equal shares.
// Implementation:
//   - Stage 1: classify empty or one-sided support without calling log(0).
//   - Stage 2: obtain the exact wide-integer ratio and order positive shares.
//   - Stage 3: use the ten-term even series near equality, direct logarithms otherwise.
//
// Behavior highlights:
//   - A zero count is a legitimate mass, not an invalid or missing dictionary coordinate.
//   - Exact cross-product equality is the only equality fast path for positive masses.
//   - The positive direct-log arguments stay representable because each nonzero
//     normalized share is at least 2^-53 and the sum is at most two.
//
// Inputs: a, b are admitted counts and A, B their positive exact totals.
// Returns: computed nonnegative contribution; reduce checks numeric invariants.
// Errors: none directly; invalid arithmetic is classified by the reduction owner.
// Determinism: fixed power order and larger exact share first in both regimes.
// Complexity: Time O(1), Space O(1); at most seriesTerms terms per bin.
// AI-Hints: do not compute log(1-d) in the direct branch, because d can round
// to one while the smaller share is positive. Do not smooth or clip contributions.
func contribution(a, b, A, B uint64) float64 {
	// Stage 1: two absent masses contribute the exact continuous-limit zero.
	if a == 0 && b == 0 {
		return 0 // Both continuous-limit terms vanish, including the sign of zero.
	}
	if a == 0 || b == 0 {
		// Only one share contributes; neither branch evaluates a zero logarithm.
		p, q := float64(a)/float64(A), float64(b)/float64(B) // All integer operands convert exactly.
		return (p + q) * math.Ln2 / 2
	}

	// Stage 2: preserve exact ratio equality before division of individual shares.
	d, leftGreater := ratio(a, b, A, B)
	if d == 0 {
		return 0 // A nonzero exact difference cannot underflow in the admitted domain.
	}
	p, q := float64(a)/float64(A), float64(b)/float64(B)
	if !leftGreater {
		p, q = q, p // Symmetric calls now execute identical arithmetic in identical order.
	}
	s := p + q // Strictly positive; each normalized share is no greater than one.

	// Stage 3a: evaluate the even series without subtracting nearly equal terms.
	if d <= seriesLimit {
		d2 := d * d              // Square only the preserved ratio; never subtract rounded shares.
		power, series := d2, 0.0 // Begin with d^2, and accumulate in ascending degree.
		for k := 1; k <= seriesTerms; k++ {
			n := 2 * k                         // Even degree; denominator is (2k-1)*2k.
			series += power / float64((n-1)*n) // Positive terms avoid cancellation.
			power *= d2                        // Next even power; fixed number of terms, no heuristic exit.
		}
		// The omitted series tail is <= d^22 / (21*22*(1-d^2)) before this scale.
		return (s / 2) * series
	}

	// Stage 3b: use the positive shares directly, even when d rounds to one.
	// Both logarithm arguments are strictly positive, and the larger term comes first.
	// Above the seam the contribution is well separated from zero relative to s;
	// cancellation here is bounded rather than catastrophic.
	return (p*math.Log(2*p/s) + q*math.Log(2*q/s)) / 2
}

// reduce computes the complete detached contribution trace and its summary.
// Full Neumaier compensation limits summation error without changing any bin value.
// Implementation:
//   - Stage 1: poll cancellation and allocate the admitted output exactly once.
//   - Stage 2: scan contributions, validate each, update first maximum and compensation.
//   - Stage 3: validate the compensated total, canonicalize zero and publish atomically.
//
// Behavior highlights:
//   - Every original coordinate is retained, including shared empty bins.
//   - The contribution is checked before it participates in the maximum or reduction.
//   - The correction is applied once at finalization; it is not another contribution.
//
// Inputs: validated borrowed histograms and positive exact totals.
// Returns: caller-owned JSResult on success, nil on every failure.
// Errors: context cancellation; ErrNumeric for a nonfinite/negative contribution
// (with original index), or a total outside the documented numerical range.
// Determinism: ascending index; strict maximum comparison; full Neumaier order.
// Complexity: Time O(k), Space O(k) output and O(1) working words.
// Notes: no input or output buffer is retained by the package.
// AI-Hints: do not replace Neumaier with simple summation or clamp the result to Ln2.
func reduce(ctx context.Context, left, right []uint64, A, B uint64) (*JSResult, error) {
	// Stage 1: do not allocate if cancellation is already observable.
	if err := checkContext(ctx); err != nil {
		return nil, err // Allocation must not follow an observed cancellation.
	}
	values := make([]float64, len(left)) // The sole variable-size output allocation.
	sum, correction := 0.0, 0.0          // Running sum and full correction are independent.
	maxIndex := 0                        // The first bin wins even when every value is zero.

	// Stage 2: process original bins in fixed ascending order.
	for i, a := range left {
		// Poll at entry and every 256 bins; allocation may have taken time.
		if i%pollStride == 0 {
			if err := checkContext(ctx); err != nil {
				return nil, err // The unpublished backing slice is not returned.
			}
		}
		c := contribution(a, right[i], A, B) // Read the matching original coordinate exactly once.
		if math.IsNaN(c) || math.IsInf(c, 0) || c < 0 {
			return nil, fmt.Errorf("bin[%d]: %w", i, ErrNumeric) // Keep the failed coordinate; never repair the value.
		}
		if c == 0 {
			c = 0 // Canonical positive zero, not a tolerance or clipping policy.
		}
		values[i] = c // Publish to private storage before comparing the first maximum.
		if c > values[maxIndex] {
			maxIndex = i // A strict comparison keeps the first computed maximum.
		}

		// Full Neumaier correction: recover low-order bits from the larger addend.
		next := sum + c // Rounded provisional sum; recover its residual separately.
		if math.Abs(sum) >= math.Abs(c) {
			correction += (sum - next) + c // Running sum has the greater magnitude.
		} else {
			correction += (c - next) + sum // Incoming contribution has the greater magnitude.
		}
		sum = next // The uncompensated running sum stays separate until finalization.
	}

	// Stage 3: check the actual compensated total, not a truncated surrogate.
	total := sum + correction
	if math.IsNaN(total) || math.IsInf(total, 0) || total < 0 || total > math.Ln2+reductionULPs*binary64Epsilon {
		return nil, ErrNumeric // An invalid reduction never escapes as a bounded substitute.
	}
	if total == 0 {
		total = 0 // Preserve exact positive zero without changing any positive value.
	}
	if err := checkContext(ctx); err != nil {
		return nil, err // No result may escape before the final cancellation boundary.
	}
	// Transfer the sole output slice only after all numerical and cancellation checks.
	return &JSResult{LeftTotal: A, RightTotal: B, Nats: total, Contributions: values, MaxIndex: maxIndex}, nil
}
