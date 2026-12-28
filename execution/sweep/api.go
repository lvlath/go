// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep exposes the canonical request evaluation and witness access.
// This file coordinates admission, exact-size allocation and atomic publication.
package sweep

import (
	"context"

	"github.com/lvlath/go/market/orderbook"
)

// Compute evaluates a single deterministic visible-depth sweep.
// A successful result is a modeled witness, even when quantity remains.
//
// Implementation:
//   - Stage 1: admit context, snapshot Metrics and explicit request in that order.
//   - Stage 2: count positive parts with the canonical walk and admit output bytes.
//   - Stage 3: allocate exactly, repeat the same walk and check scalar agreement.
//   - Stage 4: publish detached exact amounts and check cancellation before return.
//
// Behavior highlights:
//   - All matching-side ranks are available regardless of feature Depth.
//   - Price takes precedence over budget at a checked rank; equality is admitted.
//   - No positive parts implies nil Parts and both rationals, but zero Notional.
//
// Inputs:
//   - ctx: non-nil context; cancellation is polled at phases and <=256-rank blocks.
//   - book: admitted immutable snapshot, borrowed read-only until return.
//   - req: explicit tick, lot, basis-point and tick-lot constraints by value.
//
// Returns:
//   - *Result: independently owned complete witness on success; nil on error.
//   - error: first observed failure, retaining sentinel identity with errors.Is.
//
// Errors:
//   - ErrNilContext, ctx.Err(): context admission and later cancellation.
//   - ErrSnapshot: Metrics or rank-access error, also matching the underlying cause.
//   - ErrSide, ErrQuantity, ErrParticipation, ErrLimit, ErrBudget: request admission.
//   - ErrResource: output extent or defensive arithmetic/consistency refusal.
//
// Determinism:
//   - Original ascending ask or descending bid price order, with fixed stop rules.
//   - Exact integer/rational arithmetic; no iteration over unordered containers.
//
// Complexity:
//   - Time O(d) for d logically checked ranks, twice through the same kernel.
//   - Space O(k) for k positive parts plus bounded exact-number storage.
//   - Metrics has bounded constant cost in book length; no copied level arrays.
//
// Notes:
//   - Typed-nil context implementations are outside the supported domain.
//   - Concurrent calls on an unchanged book own their results independently.
//   - Unmet quantity is successful, not a partial result accompanied by an error.
//
// AI-Hints:
//   - Never use feature Depth as the execution traversal bound.
//   - Keep price and budget in the same tick-lot grid; no actual fills are inferred.
//   - Do not reuse the witness as a liquidity reservation or add spread to its cost.
func Compute(ctx context.Context, book *orderbook.SnapshotResult, req Request) (*Result, error) {
	// Admit the context before even a nil snapshot accessor can run.
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Metrics owns nil/zero snapshot classification and supplies full extents and best ticks.
	m, err := book.Metrics()
	if err != nil {
		return nil, snapshotError(err)
	}
	// Observe cancellation after the bounded metadata phase before request admission.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateRequest(req); err != nil {
		return nil, err
	}
	// Anchor the price baseline at original rank zero, independently of participation.
	n, best := m.AskCount, m.BestAsk.PriceTick
	if req.Side == Sell {
		n, best = m.BidCount, m.BestBid.PriceTick
	}
	// First pass counts without allocating parts; exact scalar facts are retained.
	first, err := walk(ctx, book, req, n, nil)
	if err != nil {
		return nil, err
	}
	// Resource admission and allocation form one bounded phase between the two walks.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := admitParts(first.count); err != nil {
		return nil, err
	}
	// Preserve nil for a zero-part witness and avoid over-allocation for short prefixes.
	var parts []Part
	if first.count > 0 {
		parts = make([]Part, first.count)
	}
	// Repeat exactly the same transition law, now writing each positive part.
	second, err := walk(ctx, book, req, n, parts)
	if err != nil {
		return nil, err
	}
	// Both passes must agree on the complete scalar witness before publication.
	if first != second {
		return nil, ErrResource
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Derive Taken by subtraction rather than summing potentially wide side totals.
	r := &Result{
		Requested: req.Lots, Taken: req.Lots - second.remaining, Remaining: second.remaining,
		Stop: second.stop, Checked: second.checked, Parts: parts,
	}
	// Final exact-number objects belong exclusively to this result.
	publishAmounts(r, second.nominal, best, req.Side)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}

// Part returns a detached scalar copy at a position in Parts, not a book rank.
// Nil receiver takes precedence over index validation; zero result has no parts.
//
// Implementation:
//   - Stage 1: reject nil receiver.
//   - Stage 2: check the position against the current Parts slice length.
//   - Stage 3: return the value-only part without exposing backing storage.
//
// Behavior highlights: skipped ranks do not generate positions in Parts.
// Inputs: r may be nil; i is a zero-based position in the witness slice.
// Returns: a value copy, or a zero Part on failure.
// Errors: ErrNilResult or ErrIndex, in that order.
// Determinism: original published part ordering, unless the caller mutates Parts.
// Complexity: O(1) time and space; no allocation.
// Notes: access does not revalidate a caller-modified witness.
// Nilability: nil receiver is explicitly rejected without dereferencing it.
// AI-Hints: use returned Rank to join a part to its original book level.
func (r *Result) Part(i int) (Part, error) {
	// Receiver identity precedes any slice or index operation.
	if r == nil {
		return Part{}, ErrNilResult
	}
	// Bounds describe positions in the compact positive-part witness.
	if i < 0 || i >= len(r.Parts) {
		return Part{}, ErrIndex
	}
	return r.Parts[i], nil
}
