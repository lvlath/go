// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor implements exact accumulation of realized monetary outcomes.
// This file owns call-local integer storage, sign classification and detached monetary fields.
package profitfactor

import "math/big"

// accumulator owns two nonnegative sums, a reusable signed operand and three counts.
// Its zero value represents a journal before any completed cycle has been consumed.
// Implementation:
//   - Stage 1: start with zero-value integers and counts.
//   - Stage 2: classify each trade and update one category through add.
//   - Stage 3: materialize exact monetary strings and counters through summary.
//
// Behavior highlights:
//   - profit and loss are nonnegative; term is signed scratch, not an aggregate.
//   - Each counter is at most the number of consumed trades.
//
// Complexity:
//   - Space O(1) on fixed Go architectures; O(64+log n) bits for n trades in a
//     variable-width model. Initial buffer growth and finalization may allocate.
//
// Notes:
//   - Single-owner, local to one Compute. Do not copy after the first operation:
//     big.Int values may share backing words when copied by value.
//
// AI-Hints:
//   - Keep the two accumulators independent; netting wins against losses destroys PF.
//   - Do not replace term with a newly allocated integer on every loop iteration.
type accumulator struct {
	profit big.Int // Exact sum of strictly positive net PnL in the caller's units.
	loss   big.Int // Exact sum of negative-trade magnitudes in the same units.
	term   big.Int // Reusable signed operand, widened before long arithmetic.
	wins   int     // Number of positive observations consumed.
	losses int     // Number of negative observations consumed.
	flat   int     // Number of exactly zero observations consumed.
}

// add classifies one closed trade and updates exactly one category.
// In particular, a negative trade contributes its magnitude without signed int64 negation.
// Implementation:
//   - Stage 1: select one of the three mutually exclusive sign cases.
//   - Stage 2: widen a nonzero operand and add profit or subtract negative PnL from loss.
//   - Stage 3: increment only the matching counter; zero changes no sum.
//
// Behavior highlights:
//   - For MinInt64, the loss increment is exactly 2^63.
//   - Reusing term avoids per-trade object construction; big.Int may grow its words.
//
// Inputs:
//   - a: non-nil, exclusively owned accumulator for the current batch.
//   - pnl: any int64 net PnL in the batch's fixed monetary unit.
//
// Returns:
//   - No separate result; a now describes one additional completed cycle.
//
// Errors:
//   - None for the admitted slice domain; a category count cannot exceed len(input).
//
// Determinism:
//   - Exact integer addition/subtraction and sign comparison; no rounding or tie policy.
//
// Complexity:
//   - Time O(ceil(B/w)) word operations for B-bit totals and w-bit words;
//     bounded O(1) time and auxiliary space per trade on fixed Go architectures.
//
// Notes:
//   - add neither reads context nor publishes state; the kernel owns both boundaries.
//
// AI-Hints:
//   - Subtract the negative big.Int from loss. Negating pnl before widening wraps MinInt64.
//   - Do not combine the loss and profit paths into a signed net balance.
func (a *accumulator) add(pnl int64) {
	switch {
	case pnl > 0:
		// Widen before addition; exact profit can exceed both machine integer ranges.
		a.profit.Add(&a.profit, a.term.SetInt64(pnl))
		a.wins++ // This observation contributes only to the winning category.
	case pnl < 0:
		// Subtract the signed wide operand; no int64 absolute value is evaluated.
		a.loss.Sub(&a.loss, a.term.SetInt64(pnl))
		a.losses++ // Even MinInt64 is a single losing cycle.
	default:
		// A flat cycle changes the sample count but neither monetary aggregate.
		a.flat++
	}
}

// summary materializes the exact monetary fields and counters of a candidate report.
// It detaches the public representation from the mutable big.Int workspace.
// Implementation:
//   - Stage 1: format both nonnegative totals as canonical decimal strings.
//   - Stage 2: copy all three counters into a fresh Result with zero ratio fields.
//
// Behavior highlights:
//   - A zero big.Int formats as "0"; positive values have no sign or leading zeros.
//
// Inputs:
//   - a: non-nil accumulated state, read-only for this operation.
//
// Returns:
//   - *Result: unpublished detached candidate; the kernel still classifies Valid/Reason.
//
// Errors:
//   - None for a correctly maintained accumulator.
//
// Determinism:
//   - Fixed field meanings; exact monetary text is independent of trade order.
//
// Complexity:
//   - Time and Space O(1) on fixed Go architectures, including bounded decimal conversion.
//     In the variable-width model the output has O(B) digits for B-bit sums.
//
// Notes:
//   - The facade must check cancellation before this candidate is returned to the caller.
//
// AI-Hints:
//   - Never return mutable integer pointers or derive audit strings from the rounded ratio.
func (a *accumulator) summary() *Result {
	// Allocate only the detached report; no aliases to big.Int backing words escape.
	return &Result{
		GrossProfitUnits: a.profit.String(), // Exact nonnegative decimal numerator.
		GrossLossUnits:   a.loss.String(),   // Exact nonnegative decimal denominator.
		Wins:             a.wins,
		Losses:           a.losses,
		Flat:             a.flat,
	}
}
