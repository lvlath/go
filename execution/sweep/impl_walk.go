// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep implements the single deterministic walk over the matching side.
// Both witness counting and materialization use the same rank transition law.
package sweep

import (
	"context"

	"github.com/lvlath/go/market/orderbook"
)

// walkState contains the comparable scalar witness facts shared by both passes.
// It intentionally holds no slices, reference-bearing numbers or snapshot handles.
// A direct comparison proves agreement of the two scalar evaluations; the single
// traversal law ensures that the materialized positive parts follow those facts.
type walkState struct {
	// remaining decreases monotonically from the admitted requested lots to zero.
	remaining uint64
	// nominal accumulates only selected lots, in exact tick-lots, not displayed capacity.
	nominal amount
	// checked includes the rejecting rank and ranks whose participation rounds to zero.
	checked int
	// count is the number of positive parts, independent of the number of inspected ranks.
	count int
	// stop starts at EndOfBook and changes only at a binding constraint or completion.
	stop Stop
}

// outsideLimit reports an adverse price relative to the enabled inclusive bound.
// The matching side determines the comparison; no budget or capacity is consulted.
//
// Implementation:
//   - Stage 1: bypass the price gate if the caller disabled it.
//   - Stage 2: compare asks against the buy ceiling or bids against the sell floor.
//   - Stage 3: reject strict violations only; equality is admitted.
//
// Behavior highlights:
//   - The gate is evaluated before budget and independently rounded capacity.
//
// Inputs:
//   - req: validated Request; Side is Buy or Sell.
//   - p: positive signed tick of the inspected matching-side rank.
//
// Returns:
//   - bool: true exactly when the enabled bound rejects p.
//
// Errors:
//   - None; the caller has admitted both the request and the signed tick.
//
// Determinism:
//   - Pure integer comparison, with no arithmetic on prices.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - Never use the buy comparison for a sell, or test budget ahead of this gate.
func outsideLimit(req Request, p int64) bool {
	// An absent price limit must not reject any admitted positive tick.
	if !req.UseLimit {
		return false
	}
	// A buy pays at most the inclusive ceiling.
	if req.Side == Buy {
		return p > req.LimitTick
	}
	// A sell receives at least the inclusive floor.
	return p < req.LimitTick
}

// walk applies the single canonical rank transition law for counting and writing.
// A nil destination counts; an exact-length destination materializes the same parts.
//
// Implementation:
//   - Stage 1: initialize the requested remainder, optional budget and rank accessor.
//   - Stage 2: poll, read, prove a positive tick, count the rank, gate price and budget.
//   - Stage 3: independently round capacity; bound taken lots by remainder and budget.
//   - Stage 4: accumulate the wide amount, optionally write a part, debit the remainder.
//   - Stage 5: finish immediately on Filled or a binding partial-level budget;
//     otherwise let the next rank, or natural book exhaustion, determine the stop.
//
// Behavior highlights:
//   - The materialization pass never selects a different arithmetic or stopping law.
//   - A zero-rounded rank increments Checked without incrementing the part count.
//   - Positive admitted price and affordability prove a positive taken quantity
//     whenever independently rounded capacity is nonzero and the request remains.
//
// Inputs:
//   - ctx: admitted context, checked before blocks of at most pollInterval ranks.
//   - book: immutable admitted snapshot; read-only scalar accessors.
//   - req: validated value policy in ticks, lots, BPS and tick-lots.
//   - n: full matching-side length from Metrics, not its feature Depth.
//   - parts: nil in the counting pass, exact admitted length in the writing pass.
//
// Returns:
//   - walkState: complete comparable witness on success; zero state on any failure.
//   - error: nil for all four successful stops, including unmet quantity.
//
// Errors:
//   - ctx.Err(): cancellation at the bounded polling points.
//   - ErrSnapshot: accessor failure or a nonpositive tick, with its orderbook cause.
//   - ErrResource: unrepresentable wide sum or an inconsistent destination extent.
//
// Determinism:
//   - Increasing original rank indices on the side selected once at entry.
//   - Every visited rank follows the same gate order in both passes.
//
// Complexity:
//   - Time O(d), Space O(1) auxiliary storage excluding the supplied parts.
//   - Scalar reads, quotient bounds and two-word accumulation take O(1) per rank.
//
// Notes:
//   - The caller owns the destination, which may contain provisional writes on
//     error; Compute never publishes that storage on failure.
//   - The complete side's total volume need not be representable in uint64.
//
// AI-Hints:
//   - Never carry fractional participation to the next rank or reorder the gates.
//   - Do not test residual budget after a fully consumed last rank; no next rank exists.
func walk(ctx context.Context, book *orderbook.SnapshotResult, req Request, n int, parts []Part) (walkState, error) {
	// EndOfBook is the natural fall-through when no next rank exists.
	s := walkState{remaining: req.Lots, stop: EndOfBook}
	// A disabled budget has admitted value zero, but its gates and debits are skipped.
	budget := req.BudgetTickLots
	// Select the real immutable accessor once; neither pass copies the book.
	read := book.Ask
	if req.Side == Sell {
		// Sell follows the owner's decreasing bid prices rather than reversing asks.
		read = book.Bid
	}
	// Visit full-side ranks in their native best-to-worst order, never feature Depth.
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
		// The owner admits only positive ticks. Retain an explicit range proof at
		// this signed-to-unsigned boundary, before either affordability or multiplication.
		p := level.PriceTick
		if p <= 0 {
			return walkState{}, snapshotError(orderbook.ErrPrice)
		}
		// The explicit positive range guard proves the uint64 conversion is exact.
		// In particular, the divisor cannot be zero and no sign bit is reinterpreted.
		price := uint64(p)
		// Price takes precedence over affordability, including an enabled zero budget.
		if outsideLimit(req, p) {
			s.stop = PriceLimit
			break
		}
		// Even a zero-capacity rank must pass affordability. Since buy prices increase,
		// failure to fund one lot here cannot be repaired by a deeper price.
		if req.UseBudget && budget < price {
			s.stop = BudgetLimit
			break
		}
		// No cross-rank carry, even when the best rank rounds to zero.
		a := available(level.VolumeLots, req.ParticipationBPS)
		if a == 0 {
			// No positive consumption exists at this rank. Preserve the original
			// coordinate by advancing only the inspection loop, not the part count.
			continue
		}
		// The request and affordability bounds apply after recording available capacity.
		taken := min(a, s.remaining)
		if req.UseBudget {
			// Affordability already guarantees a quotient of at least one. The floor
			// prevents fractional lots and proves the subsequent debit cannot wrap.
			taken = min(taken, budget/price)
		}
		// Both quantities are positive after the preceding gates.
		if err := s.nominal.add(price, taken); err != nil {
			return walkState{}, err
		}
		// The only distinction between the two passes is writing the admitted slot.
		if parts != nil {
			if s.count >= len(parts) {
				// A mismatch is a defensive refusal, never an unchecked slice write.
				return walkState{}, ErrResource
			}
			// Keep capacity before request/budget truncation as audit evidence.
			parts[s.count] = Part{Rank: rank, PriceTick: p, AvailableLots: a, TakenLots: taken}
		}
		// Count positive parts identically even when materialization is disabled.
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
		// With a positive remainder, a partially selected level can only have been
		// truncated by affordability. A fully consumed level is different: defer
		// the reason to the next rank, or return EndOfBook if no rank exists.
		if taken < a && req.UseBudget && budget < price {
			s.stop = BudgetLimit
			break
		}
	}
	// Return complete scalar facts; the facade owns consistency and publication.
	return s, nil
}
