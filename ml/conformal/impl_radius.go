// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal computes the nonnegative calibration order statistic.
// This file owns exact rank arithmetic, one-sided scores, private ordering and tie diagnostics.
package conformal

import (
	"context"
	"sort"
)

// rank admits a proposed calibration count and computes its exact one-based order statistic.
// It is the sole count-to-rank boundary for Fit, Plan.Rank and model validation.
//
// Implementation:
//   - Stage 1: validate the fraction, row limit and signed count before conversion.
//   - Stage 2: compute the ceiling by uint64 quotient and remainder.
//   - Stage 3: delegate the final checked machine-integer conversion to rankToInt.
//
// Behavior highlights:
//   - Unreduced fractions select the same rank; count+1 remains a successful rank.
//   - No floating-point approximation, interpolation or allocation is involved.
//
// Inputs:
//   - n: proposed number of rows, not an already narrowed unsigned value.
//   - p: explicit error fraction and row limit.
//
// Returns:
//   - int: rank in [1,n+1], or zero with an error.
//
// Errors:
//   - ErrPlan for invalid policy or negative n; ErrEmpty for zero; ErrBudget above MaxRows.
//   - ErrNumeric if the proven output range is violated; unreachable for admitted inputs.
//
// Determinism:
//   - Integer comparisons, multiplication, division and remainder only.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - n+1 <= 2^31-1 and Den-Num <= 2^32-2, so the product is below 2^63.
//   - The output bound is independent of the native int width on supported Go targets.
//
// AI-Hints:
//   - Keep signed admission and unsigned conversion in the same function; never
//     convert a negative count or round an error fraction through float64.
func rank(n int, p Plan) (int, error) {
	// Reject an invalid policy before inspecting or converting the proposed count.
	if !validPlan(p) {
		return 0, ErrPlan
	}
	// The explicit signed guard dominates the int-to-uint64 conversion below.
	if n < 0 {
		return 0, ErrPlan
	}
	if n == 0 {
		return 0, ErrEmpty
	}
	// The caller's limit is already bounded by MaxRowsLimit.
	if n > p.MaxRows {
		return 0, ErrBudget
	}
	// Convert the admitted nonnegative count before adding or multiplying.
	z := (uint64(n) + 1) * uint64(p.Alpha.Den-p.Alpha.Num)
	d := uint64(p.Alpha.Den)
	// Quotient plus a nonzero-remainder indicator implements ceiling exactly.
	k := z / d
	if z%d != 0 {
		k++
	}
	// Narrow only the final ceiling rank, after all unsigned arithmetic is complete.
	return rankToInt(k)
}

// rankToInt converts an exact unsigned rank to its native integer representation.
// The inclusive limit preserves the unavailable rank even on a 32-bit target.
//
// Implementation:
//   - Stage 1: compare k with the fixed maximum rank before narrowing.
//   - Stage 2: convert only inside the admitted branch; otherwise reject the range.
//
// Behavior highlights:
//   - MaxRowsLimit+1 fits every supported native int and remains admissible.
//   - No truncation, saturation or architecture-dependent rank policy is used.
//
// Inputs:
//   - k: the final one-based uint64 ceiling rank from rank.
//
// Returns:
//   - int: the unchanged rank, or zero with ErrNumeric.
//
// Errors:
//   - ErrNumeric if k exceeds MaxRowsLimit+1; unreachable for admitted plans.
//
// Determinism:
//   - One exact unsigned comparison followed by a value-preserving conversion.
//
// Complexity:
//   - Time O(1), Space O(1), with no allocation.
//
// Notes:
//   - rank guarantees 1<=k<=n+1; this boundary guards the upper conversion limit.
//
// AI-Hints:
//   - Keep the conversion inside its successful range-check branch. Do not mask
//     high bits or replace n+1 with n; the latter changes calibration availability.
//
// nolint:gosec
func rankToInt(k uint64) (int, error) {
	// The positive branch proves that the conversion preserves every admitted bit.
	if k <= MaxRowsLimit+1 {
		return int(k), nil
	}
	// A violated arithmetic invariant is an error, not an unavailable calibration.
	return 0, ErrNumeric
}

// score evaluates max(0, lower-target, target-upper) on one fully validated example.
// Only the violated side is evaluated; an interior or touching target yields canonical positive zero.
//
// Implementation:
//   - Stage 1: compare the target with the lower endpoint, then the upper endpoint.
//   - Stage 2: subtract only the violated side via outward; do not form both distances.
//   - Stage 3: return the least representable upper bound of the positive distance,
//     or exact +0 when neither endpoint is violated.
//
// Behavior highlights:
//   - A wide interval and a target inside it never require any subtraction.
//   - This avoids unnecessary overflow of an irrelevant opposite-sign difference.
//
// Inputs: r, an admitted finite Example with Base.Lower<=Base.Upper.
// Returns: finite nonnegative score in the original target units, or zero/error.
// Errors: ErrNumeric from outward, never an invalid-input sentinel at this stage.
// Determinism: lower comparison first, then upper; one prescribed TwoSum at most.
// Complexity: Time O(1), Space O(1), no allocation on success.
// Notes: the facade validates every row before this function can run.
// AI-Hints: signed CQR or unconditional computation of both differences changes this contract.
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
//
// Implementation:
//   - Stage 1: poll at the phase boundary and allocate the admitted n-score payload.
//   - Stage 2: evaluate every score in original input order, including unavailable ranks.
//   - Stage 3: bracket the non-interruptible standard sort with context checks.
//   - Stage 4: select the one-based rank and count exact predecessors and ties, or
//     retain the unavailable state without substituting the largest score.
//   - Stage 5: copy the scalar state into Calibration and publish after the final poll.
//
// Behavior highlights:
//   - Validation has already completed; indexed arithmetic errors retain the source row.
//   - The unavailable case still validates all arithmetic, not just sample adequacy.
//
// Inputs: ctx, active context; rows, borrowed validated examples; p, admitted plan;
// k, exact rank in [1,len(rows)+1] calculated at the canonical count boundary.
// Returns: a detached FitResult with value-only Model, or nil on any error.
// Errors: indexed ErrNumeric or ctx.Err; no partial result or retained work buffer.
// Determinism: original score traversal, ascending numeric order, exact tie counts.
// Complexity: Time O(n log n), Space O(n) scratch and O(1) retained state.
// Notes: polling is bounded by row work except during the standard sort.
// AI-Hints: do not reorder input rows, interpolate scores or skip an unavailable sample's arithmetic.
func fit(ctx context.Context, rows []Example, p Plan, k int) (*FitResult, error) {
	// Stage 1: check the phase boundary before allocating the validated payload.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The rank and scratch length were admitted before any input arithmetic.
	n := len(rows)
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
