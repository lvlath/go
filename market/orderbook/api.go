// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook exposes the canonical snapshot and rank access facade.
package orderbook

import "context"

// Analyze validates and owns a complete two-sided book.
// Depth selects feature aggregation, not the retained rank extent.
// Implementation:
//   - Stage 1: admit context, shape, limits and depth.
//   - Stage 2: validate both full sides and reject crossing.
//   - Stage 3: aggregate prefixes, copy full sides and check cancellation.
//
// Behavior highlights: no sorting, merging, filtering or partial results.
// Inputs: ctx must obey context.Context; bids and asks are borrowed read-only;
// depth is in [1,min(len(bids),len(asks))].
// Returns: an owning non-nil snapshot on success, nil on any error.
// Errors: ErrNilContext, ctx.Err(), ErrNilSide, ErrEmptySide, ErrLimit,
// ErrDepth, ErrPrice, ErrVolume, ErrOrder, ErrCrossed, ErrOverflow, in phase order.
// Determinism: bid before ask; rank increasing; price before volume before order.
// Complexity: O(nb+na+depth) time, O(nb+na) memory, max 2 MiB level payload.
// Notes: caller mutation is allowed only after return; OOM is not a domain error.
// AI-Hints: do not fabricate L2 or sum the tails outside the feature prefix.
func Analyze(ctx context.Context, bids, asks []Level, depth int) (*SnapshotResult, error) {
	if err := validateShape(ctx, bids, asks, depth); err != nil {
		return nil, err
	}
	if err := validateBook(ctx, bids, asks); err != nil {
		return nil, err
	}
	return buildSnapshot(ctx, bids, asks, depth)
}

// Metrics returns a fresh exact feature summary of the immutable snapshot.
// Each rational is independently owned and can be mutated by the caller.
// Implementation: validate receiver, construct bounded-width exact features.
// Inputs: a successful snapshot, or an invalid nil/zero receiver.
// Returns: detached Metrics; zero Metrics on failure.
// Errors: ErrNilResult or ErrUninitialized, in that order.
// Determinism: exact arithmetic from fixed best levels and prefix sums.
// Complexity: O(1) time and space for fixed input widths, with rational allocations.
// Notes: no full-book rescan; concurrent reads are safe.
// AI-Hints: WeightedMid uses best lots only and is not Stoikov micro-price.
func (r *SnapshotResult) Metrics() (Metrics, error) {
	if err := validateResult(r); err != nil {
		return Metrics{}, err
	}
	return computeMetrics(r), nil
}

// Bid returns the bid at the requested zero-based rank by value.
// The full side is readable, including ranks outside feature depth.
// Implementation: check receiver, check rank, return one value.
// Inputs: rank in [0,BidCount).
// Returns: detached Level, or zero Level on error.
// Errors: ErrNilResult, ErrUninitialized, ErrIndex in that order.
// Determinism: original best-to-worst order; no sorting.
// Complexity: O(1) time and space, no allocation on success.
// Notes: displayed lots are not an execution guarantee.
// AI-Hints: never use Depth as the bound on rank access.
func (r *SnapshotResult) Bid(rank int) (Level, error) {
	if err := validateResult(r); err != nil {
		return Level{}, err
	}
	if rank < 0 || rank >= len(r.bids) {
		return Level{}, ErrIndex
	}
	return r.bids[rank], nil
}

// Ask returns the ask at the requested zero-based rank by value.
// The full side is readable, including ranks outside feature depth.
// Implementation: check receiver, check rank, return one value.
// Inputs: rank in [0,AskCount).
// Returns: detached Level, or zero Level on error.
// Errors: ErrNilResult, ErrUninitialized, ErrIndex in that order.
// Determinism: original best-to-worst order; no sorting.
// Complexity: O(1) time and space, no allocation on success.
// Notes: displayed lots are not an execution guarantee.
// AI-Hints: never use Depth as the bound on rank access.
func (r *SnapshotResult) Ask(rank int) (Level, error) {
	if err := validateResult(r); err != nil {
		return Level{}, err
	}
	if rank < 0 || rank >= len(r.asks) {
		return Level{}, ErrIndex
	}
	return r.asks[rank], nil
}
