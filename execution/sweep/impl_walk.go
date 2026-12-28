// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep implements the single deterministic walk over the matching side.
// Both witness counting and materialization use the same rank transition law.
package sweep

import (
	"context"

	"github.com/lvlath/go/market/orderbook"
)

// walkState contains comparable scalar witness facts shared by both passes.
// The part count differs from checked ranks when capacity rounds to zero.
type walkState struct {
	remaining      uint64
	nominal        amount
	checked, count int
	stop           Stop
}

// walk is the only traversal law. A nil destination counts; an exact-length
// destination additionally materializes the same positive parts.
// Implementation: poll -> read -> price -> affordability -> participation ->
// bounded consumption -> exact amount and part -> completion/partial-budget stop.
// Inputs: admitted context, immutable snapshot, validated request, full side length,
// and optional exact-size destination owned by the current invocation.
// Returns: complete scalar witness on success, zero state on any error.
// Errors: context cancellation, dual-class snapshot error or defensive ErrResource.
// Determinism: increasing rank indices for both sides; same branches in both passes.
// Complexity: O(d) time, O(1) auxiliary storage excluding the supplied parts.
// AI-Hints: do not test residual budget after a fully consumed last rank.
func walk(ctx context.Context, book *orderbook.SnapshotResult, req Request, n int, parts []Part) (walkState, error) {
	// EndOfBook is the natural fall-through when no next rank exists.
	s := walkState{remaining: req.Lots, stop: EndOfBook}
	budget := req.BudgetTickLots
	// Select the real immutable accessor once; neither pass copies the book.
	read := book.Ask
	if req.Side == Sell {
		read = book.Bid
	}
	for rank := 0; rank < n; rank++ {
		// Poll at phase entry and before every bounded block of logical work.
		if rank%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return walkState{}, err
			}
		}
		// A successful accessor returns an admitted positive scalar level.
		level, err := read(rank)
		if err != nil {
			return walkState{}, snapshotError(err)
		}
		// The rejecting rank is part of the logical inspection count.
		s.checked++
		// Price takes precedence over affordability, including an enabled zero budget.
		p := level.PriceTick
		if req.UseLimit && ((req.Side == Buy && p > req.LimitTick) || (req.Side == Sell && p < req.LimitTick)) {
			s.stop = PriceLimit
			break
		}
		// Snapshot admission proves p>0, so unsigned conversion and division are valid.
		price := uint64(p)
		if req.UseBudget && budget < price {
			s.stop = BudgetLimit
			break
		}
		// No cross-rank carry, even when the best rank rounds to zero.
		a := available(level.VolumeLots, req.ParticipationBPS)
		if a == 0 {
			continue
		}
		// The request and affordability bounds apply after recording available capacity.
		taken := min(a, s.remaining)
		if req.UseBudget {
			taken = min(taken, budget/price)
		}
		// Both quantities are positive after the preceding gates.
		if err := s.nominal.add(price, taken); err != nil {
			return walkState{}, err
		}
		// The only distinction between the two passes is writing the admitted slot.
		if parts != nil {
			if s.count >= len(parts) {
				return walkState{}, ErrResource
			}
			parts[s.count] = Part{Rank: rank, PriceTick: p, AvailableLots: a, TakenLots: taken}
		}
		s.count++
		// Subtraction is safe by the remaining-request bound; no total-side sum exists.
		s.remaining -= taken
		// The quotient bound proves this multiplication fits the remaining budget.
		if req.UseBudget {
			budget -= price * taken
		}
		// Completion has priority over any residual-budget consideration.
		if s.remaining == 0 {
			s.stop = Filled
			break
		}
		// Full consumption defers the reason to the next rank or natural book end.
		if taken < a && req.UseBudget && budget < price {
			s.stop = BudgetLimit
			break
		}
	}
	return s, nil
}
