// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk computes exact empirical rank and atomic tail mass.
// This file verifies integer bounds before publication and binary64 rounding.
package tailrisk

import (
	"context"
	"math/big"
)

// mass constructs the exact rank, tail and boundary witnesses using local integers.
// It selects the empirical left quantile and integrates exactly the required upper-tail mass.
//
// Implementation:
//   - Stage 1: compute ceil(n*a/b) with wide quotient and remainder; select the ascending rank.
//   - Stage 2: count strict and tied losses, summing only strict losses with a reusable signed operand.
//   - Stage 3: form T, B and the weighted numerator; verify rank, mass and convexity before division.
//   - Stage 4: reduce the rational, observe cancellation, round once and format canonical evidence.
//
// Behavior highlights:
//   - All int64 inputs remain signed; no negation of MinInt64 or floating rank selection.
//   - The weighted numerator may exceed int64 even when the final ES is within the observed range.
//   - A boundary-only tail and a zero boundary mass are both valid.
//
// Inputs:
//   - ctx: usable admitted context.
//   - x: nonempty ascending private cohort; combined size already admitted.
//   - level: canonical fraction a/b with 0<a<b.
//
// Returns:
//   - Complete detached candidate Result; Result{} on any failure. Compute still gates publication.
//
// Errors:
//   - ctx.Err(): scan or pre-format cancellation.
//   - errInvariant: defensive exact rank, boundary mass or convexity violation, unreachable for correct admitted input.
//
// Determinism:
//   - Ascending exact scan; canonical rational and decimal formatting independent of tie positions.
//
// Complexity:
//   - Time O(n) and O(1) additional workspace on fixed-width Go architectures; bounded integer words, rational reduction and strings are included.
//
// Notes:
//   - Use fresh local big.Int values and pointer operands. On 64-bit Go the size guard bounds masses below 2^91 and the weighted numerator magnitude below 2^154.
//
// AI-Hints:
//   - Do not divide by the strict exceedance count or include all boundary ties.
//   - Compare exact cross-products before Rat.Float64; rounded MaxInt64 can equal 2^63.
//   - Never shallow-copy populated big.Int values or convert the operands to float64 before division.
func mass(ctx context.Context, x []int64, level Level) (Result, error) {
	n := len(x) // Nonempty by the facade; the maximum size is already admitted.
	// Stage 1: widen the inputs before multiplication, even when n*a exceeds int64.
	var count, a, b, rank, rem, one big.Int
	count.SetInt64(int64(n))
	a.SetUint64(uint64(level.Numerator))
	b.SetUint64(uint64(level.Denominator))
	one.SetInt64(1)              // The exact increment for a nonintegral rank.
	rank.Mul(&count, &a)         // Form n*a without fixed-width overflow.
	rank.QuoRem(&rank, &b, &rem) // Positive divisor: quotient is floor(n*a/b).
	if rem.Sign() != 0 {
		rank.Add(&rank, &one) // Only a nonzero remainder requires the ceiling increment.
	}
	if rank.Sign() <= 0 || rank.Cmp(&count) > 0 {
		return Result{}, errInvariant // Prove index range before narrowing to native int.
	}
	r := int(rank.Int64()) // 1 <= rank <= n proves this conversion is lossless.
	v := x[r-1]            // The ascending order statistic is exact int64, not an interpolation.

	// Stage 2: count the whole tied atom and sum strictly larger losses exactly.
	m, c := 0, 0
	var sum, term big.Int // Reuse term; never copy a populated big.Int by value.
	for i, loss := range x {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err // No partially accumulated report can escape.
			}
		}
		if loss > v {
			m++                                // Strict tail observations each carry a full observation mass.
			sum.Add(&sum, term.SetInt64(loss)) // Widen signed loss without negation.
		} else if loss == v {
			c++ // Ties are counted here, but only the required mass is valued below.
		}
		// Losses below v contribute neither strict mass nor boundary mass.
	}

	// Stage 3: compute exact observation subunits and the weighted numerator.
	var tail, boundary, limit, numerator, lower, upper big.Int
	tail.Sub(&b, &a)                          // Positive difference because the level lies in (0,1).
	tail.Mul(&tail, &count)                   // T = n*(b-a): total mass in units of 1/b.
	boundary.Mul(&b, term.SetInt64(int64(m))) // Full strict mass b*m.
	boundary.Sub(&tail, &boundary)            // B = T-b*m, possibly zero or fractional in observation units.
	limit.Mul(&b, term.SetInt64(int64(c)))    // The available total atom mass b*c.
	numerator.Mul(&b, &sum)                   // Value of all strict observations in subunits.
	term.Mul(&boundary, term.SetInt64(v))     // Signed value of only the selected boundary mass.
	numerator.Add(&numerator, &term)          // Weighted total b*S+B*v; no floating arithmetic.
	lower.Mul(&tail, term.SetInt64(v))        // Cross-multiplied lower bound VaR*T.
	upper.Mul(&tail, term.SetInt64(x[n-1]))   // Cross-multiplied observed maximum*T.
	// Rank inequalities, mass availability and exact convexity must hold together.
	// Counts are bounded by n; m+c and n-r+1 cannot overflow native int.
	if m > n-r || m+c < n-r+1 || x[0] > v ||
		tail.Sign() <= 0 || boundary.Sign() < 0 || boundary.Cmp(&limit) > 0 ||
		numerator.Cmp(&lower) < 0 || numerator.Cmp(&upper) > 0 {
		return Result{}, errInvariant // Never round or normalize away a failed invariant.
	}

	// Stage 4: reduce a positive-denominator ratio, preserving its signed numerator.
	var exact big.Rat
	exact.SetFrac(&numerator, &tail) // Validated T>0 makes division safe.
	if err := ctx.Err(); err != nil {
		return Result{}, err // Gate decimal formatting and binary64 conversion.
	}
	es, _ := exact.Float64() // Single nearest-even rounding; exact zero gives +0.
	// Canonical decimal witnesses contain no mutable big-number storage.
	return Result{
		Level: level, N: n, Defined: true, // Preserve canonical admission evidence.
		Rank: r, VaR: v, StrictlyWorse: m, Tied: c, // Exact order and atom evidence.
		TailMass: tail.String(), BoundaryMass: boundary.String(), // Nonnegative integer subunits.
		ESNumerator: exact.Num().String(), ESDenominator: exact.Denom().String(), // Reduced exact fraction.
		ES: es, // Rounded display value; Compute checks context again before publication.
	}, nil
}
