// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall admits the policy, benchmarks and entire execution ledger.
// This file establishes safe quantity and time arithmetic before wide computation.
package shortfall

import (
	"context"
	"fmt"

	"github.com/lvlath/go/market/impact"
)

// validateHeader checks policy, resource extent, order and benchmarks in that order.
// Clock subtraction is reached only after its nonnegative operands are ordered.
// Complexity: O(1) time and space. No input rows are inspected.
func validateHeader(order impact.Order, fills []Fill, opts Options) error {
	// Decision belongs to the horizon policy; short circuit before subtraction.
	if order.DecisionNS < 0 || opts.EndNS <= order.DecisionNS || opts.CutNS < order.DecisionNS ||
		opts.MaxAgeNS < 0 || opts.MaxAgeNS >= opts.EndNS-order.DecisionNS || opts.AtomsPerTickLot == 0 ||
		(opts.Complete && opts.CutNS < opts.EndNS) {
		return ErrOptions
	}
	if len(fills) > impact.MaxFills {
		return ErrResource
	}
	if (order.Side != impact.Buy && order.Side != impact.Sell) || order.Lots == 0 {
		return ErrOrder
	}
	if !validQuote(order.Reference, order.DecisionNS, opts.MaxAgeNS) {
		return ErrQuote
	}
	// Missing terminal evidence has no hidden quote payload.
	if !opts.HasEndQuote {
		if opts.EndQuote != (impact.Quote{}) {
			return ErrQuote
		}
	} else if opts.CutNS < opts.EndNS || !validQuote(opts.EndQuote, opts.EndNS, opts.MaxAgeNS) {
		return ErrQuote
	}
	return nil
}

// validQuote checks the impact quote law at a fixed benchmark boundary.
// It cannot certify source provenance or that the witness is the latest eligible quote.
// Complexity: O(1) time and space; age subtraction is nonnegative and representable.
func validQuote(q impact.Quote, boundary, age int64) bool {
	return q.EventNS >= 0 && q.AvailableNS >= q.EventNS && q.AvailableNS <= boundary &&
		boundary-q.EventNS <= age && q.BidTick > 0 && q.AskTick > q.BidTick
}

// ledgerCounts carries only fully admitted scalar population weights.
// Missing fees are a subset of confirmed lots, hence both sums fit uint64.
type ledgerCounts struct{ known, missingFees uint64 }

// validateLedger checks rows in delivery order with sequence-first precedence.
// It returns no usable counts on error and polls before blocks of 128 rows.
// Complexity: O(n) time, O(1) auxiliary space.
func validateLedger(ctx context.Context, order impact.Order, fills []Fill, opts Options) (ledgerCounts, error) {
	var counts ledgerCounts
	var sequence uint64
	var available int64
	for i, f := range fills {
		if i%contextBlock == 0 {
			if err := ctx.Err(); err != nil {
				return ledgerCounts{}, err
			}
		}
		// Sequence starts at zero; valid first delivery time is nonnegative.
		if f.Sequence <= sequence || (i > 0 && f.AvailableNS < available) {
			return ledgerCounts{}, rowError(i, ErrSequence)
		}
		// Late delivery is legal; an execution at EndNS is not.
		if f.EventNS < order.DecisionNS || f.EventNS >= opts.EndNS || f.AvailableNS < f.EventNS ||
			f.AvailableNS > opts.CutNS || f.PriceTick <= 0 || f.Lots == 0 {
			return ledgerCounts{}, rowError(i, ErrFill)
		}
		// Compare against the remaining budget before adding unsigned quantities.
		if f.Lots > order.Lots-counts.known {
			return ledgerCounts{}, rowError(i, ErrOverfill)
		}
		if !f.FeeKnown {
			if f.FeeAtoms != 0 {
				return ledgerCounts{}, rowError(i, ErrFee)
			}
			counts.missingFees += f.Lots
		}
		counts.known += f.Lots
		sequence, available = f.Sequence, f.AvailableNS
	}
	return counts, nil
}

// rowError retains the original delivery index and sentinel identity.
func rowError(i int, err error) error { return fmt.Errorf("fill[%d]: %w", i, err) }
