// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import (
	"context"
	"math/big"
)

// measureValidated runs the sole numerical kernel over fully admitted rows.
func measureValidated(ctx context.Context, order Order, fills []Fill, opts Options) (*Result, error) {
	r := &Result{RemainingLots: order.Lots}
	if len(fills) > 0 {
		r.Rows = make([]Row, len(fills))
	}
	// Reuse bounded wide scratch; only published rationals and rows are retained.
	var ref, price, mark, cost, move, markout, weight, scratch big.Int
	var all, matchedCost, matchedMove, matchedMarkout big.Int
	midpoint2(&ref, order.Reference)
	for i, f := range fills {
		if i%contextBlock == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// The previous pass proved horizon and quantity arithmetic safe.
		due := f.EventNS + opts.HorizonNS
		price.SetInt64(f.PriceTick)
		price.Lsh(&price, 1)
		signedDiff(&cost, &price, &ref, order.Side)
		weight.SetUint64(f.Lots)
		weightedAdd(&all, &cost, &weight, &scratch)
		row := Row{Index: i, Sequence: f.Sequence, Lots: f.Lots, DueNS: due, Cost: average(&cost, 1)}
		r.RemainingLots -= f.Lots
		switch {
		case due > opts.CutNS:
			row.Status = Pending
			r.PendingLots += f.Lots
		case !f.HasMark:
			row.Status = Missing
			r.MissingLots += f.Lots
		default:
			row.Status = Matched
			r.MatchedLots += f.Lots
			midpoint2(&mark, f.Mark)
			signedDiff(&move, &mark, &ref, order.Side)
			signedDiff(&markout, &mark, &price, order.Side)
			row.Move = average(&move, 1)
			row.Markout = average(&markout, 1)
			// All three matched numerators use precisely the same lots.
			weightedAdd(&matchedCost, &cost, &weight, &scratch)
			weightedAdd(&matchedMove, &move, &weight, &scratch)
			weightedAdd(&matchedMarkout, &markout, &weight, &scratch)
		}
		r.Rows[i] = row
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r.FilledLots = order.Lots - r.RemainingLots
	r.CostAll = average(&all, r.FilledLots)
	r.CostMatched = average(&matchedCost, r.MatchedLots)
	r.MoveMatched = average(&matchedMove, r.MatchedLots)
	r.MarkoutMatched = average(&matchedMarkout, r.MatchedLots)
	// Publication is atomic from the caller's perspective.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}
