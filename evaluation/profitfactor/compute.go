// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor defines the canonical one-pass numerical kernel.
// This file scans admitted trades, classifies denominator availability and rounds the exact ratio.
package profitfactor

import (
	"context"
	"math"
	"math/big"
)

// contextCheckInterval is the maximum number of trades processed between context polls.
// Index zero is polled as well, and the facade supplies the final publication gate.
const contextCheckInterval = 1024

// compute scans admitted trades exactly once and builds a detached report candidate.
// It distinguishes undefined ratios from measured zero before exact rational division.
// Implementation:
//   - Stage 1: initialize call-local state and scan in increasing index order,
//     polling context at index zero and each contextCheckInterval boundary.
//   - Stage 2: materialize exact sums/counts; distinguish empty and zero-loss batches.
//   - Stage 3: for positive loss, form the exact ratio and round once to binary64;
//     reject an out-of-range exact value before setting Valid.
//
// Behavior highlights:
//   - All-zero and all-winning nonempty journals are undefined; loss-only is valid +0.
//   - big.Rat.Float64's exactness flag is not analytical validity.
//
// Inputs:
//   - ctx: already admitted non-nil context; may be canceled during computation.
//   - netPnLUnits: read-only completed-cycle outcomes in one common monetary unit.
//
// Returns:
//   - *Result: detached complete candidate; nil on error. Compute owns publication.
//
// Errors:
//   - ctx.Err(): observed at a scan checkpoint.
//   - ErrOverflow: defensive exact range check; unreachable for an addressable int64 slice.
//
// Determinism:
//   - Increasing input indices, exact commutative sums, one nearest-even rounding.
//
// Complexity:
//   - Time O(n), Space O(1) on fixed Go architectures including output; sums require
//     at most 126 bits on 64-bit and 94 on 32-bit. For variable-width analysis, see doc.go.
//
// Notes:
//   - No sorting, additional validation scan or input-sized workspace.
//
// AI-Hints:
//   - Test loss.Sign before SetFrac: a zero denominator is undefined, not infinity.
//   - Do not convert either monetary sum to float64 before division or drop the
//     final publication gate in Compute when changing this kernel.
func compute(ctx context.Context, netPnLUnits []int64) (*Result, error) {
	// Stage 1: exact signed classification with periodic cancellation.
	var totals accumulator // Zero value initializes exact sums and counts.
	for i, pnl := range netPnLUnits {
		// Bound cancellation latency by one block of trades, not elapsed wall time.
		if i%contextCheckInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err // Discard the local accumulator without publication.
			}
		}
		totals.add(pnl) // One sign classification and at most one exact sum update.
	}

	// Stage 2: materialize monetary fields and classify undefined ratios.
	result := totals.summary()
	switch {
	case len(netPnLUnits) == 0:
		result.Reason = ReasonNoTrades // No observations; zero counts and sums.
	case totals.loss.Sign() == 0:
		result.Reason = ReasonNoLosses // Observations exist, but division is undefined.
	default:
		// Stage 3: the denominator is positive. SetFrac is exact; Float64
		// rounds once to nearest-even. Its exactness flag is not validity.
		var ratio big.Rat
		ratio.SetFrac(&totals.profit, &totals.loss)
		value, _ := ratio.Float64()
		// The public domain bounds PF below 2^126. Defensively reject an
		// exact value beyond MaxFloat64, even if rounded to that endpoint.
		// Short circuit avoids constructing the bound on the admitted path.
		if value >= math.MaxFloat64 && ratio.Cmp(new(big.Rat).SetFloat64(math.MaxFloat64)) > 0 {
			return nil, ErrOverflow
		}
		result.Value = value // Includes measured +0 when profit is zero.
		result.Valid = true  // Positive loss defines the ratio even if it rounded.
	}
	return result, nil // Compute still checks context before publication.
}
