// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact implements the canonical filled execution attribution kernel.
// This file owns status classification, exact accumulation and atomic publication.
package impact

import (
	"context"
	"math/big"
)

// measureValidated runs one linear numerical pass over an entirely admitted ledger.
// It keeps four independent numerators and preserves original indices without a join or sort.
//
// Implementation:
//   - Stage 1: allocate exact-length output and initialize bounded reusable integers.
//   - Stage 2: compute Cost for every fill; classify maturity and accumulate only present marks.
//   - Stage 3: publish population-specific averages and observe final cancellation.
//
// Inputs:
//   - ctx and all scalar/ledger fields have passed the canonical admission stages.
//
// Returns:
//   - an independently owned report or nil on cancellation.
//
// Determinism:
//   - original input order, fixed status partition, exact integer sums.
//
// Complexity:
//   - O(n) time, O(n) owning rows/rationals, O(1) bounded scratch.
//
// AI-Hints:
//   - never reuse published Rat objects as scratch or mix the four population sums.
func measureValidated(ctx context.Context, order Order, fills []Fill, opts Options) (*Result, error) {
	// Stage 1: retain the requested residual, including any canceled unexecuted lots.
	r := &Result{RemainingLots: order.Lots}
	// Preserve nil Rows on an explicitly empty ledger; allocate exactly once otherwise.
	if len(fills) > 0 {
		r.Rows = make([]Row, len(fills))
	}
	// Every scratch integer is local to this invocation and reused between rows.
	var ref, price, mark, cost, move, markout, weight, scratch big.Int
	var all, matchedCost, matchedMove, matchedMarkout big.Int
	// A fixed local denominator suffices for per-row double ticks. SetFrac copies it.
	// Aggregate denominators are different and may occupy 65 bits.
	var two big.Int
	two.SetInt64(2)
	midpoint2(&ref, &scratch, order.Reference)
	// Stage 2: preserve source order even when execution timestamps run backwards.
	for i, f := range fills {
		// Poll before each block; at most contextBlock rows occur between checks.
		if i%contextBlock == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Complete admission proved this addition and the remaining-lot subtraction safe.
		due := f.EventNS + opts.HorizonNS
		// Widen before doubling P; the reference already holds bid+ask in double ticks.
		price.SetInt64(f.PriceTick)
		price.Lsh(&price, 1)
		// Every confirmed lot contributes to CostAll, regardless of mark readiness.
		signedDiff(&cost, &price, &ref, order.Side)
		weight.SetUint64(f.Lots)
		weightedAdd(&all, &cost, &weight, &scratch)
		// SetFrac owns its result words; subsequent reuse of cost/two cannot change the row.
		row := Row{Index: i, Sequence: f.Sequence, Lots: f.Lots, DueNS: due, Cost: new(big.Rat).SetFrac(&cost, &two)}
		r.RemainingLots -= f.Lots
		// Partition the filled weight exactly once; malformed marks never reach this switch.
		switch {
		case due > opts.CutNS:
			// A future horizon is not a missing observation. Keep both optional metrics nil.
			row.Status = Pending
			r.PendingLots += f.Lots
		case !f.HasMark:
			// The deadline elapsed without an admitted witness; do not impute a midpoint.
			row.Status = Missing
			r.MissingLots += f.Lots
		default:
			// Matched rows contribute the same positive weight to all three matched metrics.
			row.Status = Matched
			r.MatchedLots += f.Lots
			// Reuse scratch for the ask; no live product remains after weightedAdd returns.
			midpoint2(&mark, &scratch, f.Mark)
			signedDiff(&move, &mark, &ref, order.Side)
			signedDiff(&markout, &mark, &price, order.Side)
			// Publish each per-lot difference independently, including exact zero.
			row.Move = new(big.Rat).SetFrac(&move, &two)
			row.Markout = new(big.Rat).SetFrac(&markout, &two)
			// Accumulate all three original integers on the identical matched population.
			weightedAdd(&matchedCost, &cost, &weight, &scratch)
			weightedAdd(&matchedMove, &move, &weight, &scratch)
			weightedAdd(&matchedMarkout, &markout, &weight, &scratch)
		}
		// Publish into private result storage at the original source index, not a compacted rank.
		r.Rows[i] = row
	}
	// Stage 3: do not finalize aggregates if the last block was canceled.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Derive total filled weight from the checked residual; each status sum is bounded by it.
	r.FilledLots = order.Lots - r.RemainingLots
	// Never substitute FilledLots into the three matched denominators.
	r.CostAll = average(&all, r.FilledLots)
	r.CostMatched = average(&matchedCost, r.MatchedLots)
	r.MoveMatched = average(&matchedMove, r.MatchedLots)
	r.MarkoutMatched = average(&matchedMarkout, r.MatchedLots)
	// A final cancellation checkpoint prevents publication of an interrupted report.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}
