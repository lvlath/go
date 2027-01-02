// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall computes exact adverse costs in doubled settlement atoms.
// This file owns the sole numerical kernel and independent rational publication.
package shortfall

import (
	"context"
	"math/big"

	"github.com/lvlath/go/market/impact"
)

// doubledMid expands both ticks before adding them to avoid int64 overflow.
// The destination owns its words; scratch is reused by the caller.
// Complexity: O(1) for the fixed-width tick domain.
func doubledMid(dst, scratch *big.Int, q impact.Quote) {
	dst.SetInt64(q.BidTick)
	dst.Add(dst, scratch.SetInt64(q.AskTick))
}

// atomsRat publishes a detached reduced fraction from a doubled atom numerator.
// SetFrac copies both integers; its denominator is strictly positive.
// Complexity: O(1) for bounded input widths.
func atomsRat(n, denominator *big.Int) *big.Rat { return new(big.Rat).SetFrac(n, denominator) }

// measureValidated folds the admitted ledger into a constant number of wide integers.
// It preserves masks and checks cancellation before publishing any result.
// Complexity: O(n) time, O(1) scratch and retained space for fixed input domains.
func measureValidated(ctx context.Context, order impact.Order, fills []Fill, opts Options, counts ledgerCounts) (*Result, error) {
	// Set the signed atom scale in wide arithmetic, including MaxUint64.
	var scale, sign, two, reference, scratch big.Int
	sign.SetInt64(buySign)
	if order.Side == impact.Sell {
		sign.SetInt64(sellSign)
	}
	scale.SetUint64(opts.AtomsPerTickLot)
	scale.Mul(&scale, &sign)
	two.SetInt64(doubleScale)
	doubledMid(&reference, &scratch, order.Reference)

	// Reuse operands and accumulators; no per-fill rational or retained row is needed.
	var price, fees, delta, weight big.Int
	for i, f := range fills {
		if i%contextBlock == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Widen before doubling the execution tick and subtracting the reference.
		delta.SetInt64(f.PriceTick)
		delta.Mul(&delta, &two)
		delta.Sub(&delta, &reference)
		delta.Mul(&delta, weight.SetUint64(f.Lots))
		price.Add(&price, &delta)
		// Unknown fees have zero payload after admission, but remain masked at publication.
		fees.Add(&fees, scratch.SetInt64(f.FeeAtoms))
	}
	// Apply the shared signed scale once, then move the fee sum onto the doubled grid.
	price.Mul(&price, &scale)
	fees.Mul(&fees, &two)
	r := &Result{KnownLots: counts.known, MissingFeeLots: counts.missingFees,
		Pending: opts.CutNS < opts.EndNS, Incomplete: !opts.Complete,
		ResidualKnown: opts.Complete, PriceAtoms: atomsRat(&price, &two)}
	if counts.missingFees == 0 {
		r.FeeAtoms = atomsRat(&fees, &two)
	}

	// Only independently certified completeness permits any residual calculation.
	var opportunity, terminal, total big.Int
	if r.ResidualKnown {
		r.ResidualLots = order.Lots - counts.known
		r.MissingMark = r.ResidualLots > 0 && !opts.HasEndQuote
		if !r.MissingMark {
			if r.ResidualLots > 0 {
				doubledMid(&terminal, &scratch, opts.EndQuote)
				opportunity.Sub(&terminal, &reference)
				opportunity.Mul(&opportunity, weight.SetUint64(r.ResidualLots))
				opportunity.Mul(&opportunity, &scale)
			}
			// The zero residual is an exact zero even without a terminal quote.
			r.OpportunityAtoms = atomsRat(&opportunity, &two)
		}
		if r.FeeAtoms != nil && r.OpportunityAtoms != nil {
			// Publish from exact integer sums, never from a shared mutable rational.
			total.Add(&price, &fees)
			total.Add(&total, &opportunity)
			r.TotalAtoms = atomsRat(&total, &two)
		}
	}
	// Cancellation discards even a locally assembled result.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}
