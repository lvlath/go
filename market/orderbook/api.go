// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook exposes the canonical snapshot and rank access facade.
// This file admits inputs and projects immutable state without alternative arithmetic.
package orderbook

import "context"

// Analyze validates and owns a complete two-sided aggregated order book.
// The explicit feature depth selects volume prefixes, not the retained rank extent.
//
// Implementation:
//   - Stage 1: admit context, side presence, nonempty lengths, resource limits and depth.
//   - Stage 2: validate every bid and ask in rank order, then reject a locked/crossed top.
//   - Stage 3: aggregate checked prefixes, copy both full sides and poll before publication.
//
// Behavior highlights:
//   - Nothing is sorted, merged, filtered or fabricated; malformed tails invalidate the book.
//   - Each prefix fits uint64 independently; the unused tail has no sum constraint.
//   - Cancellation is polled at phase entry and before blocks of at most 256 levels.
//
// Inputs:
//   - ctx: non-nil context obeying context.Context; typed-nil implementations are unsupported.
//   - bids: positive integer ticks/lots, strictly descending by price, best first.
//   - asks: positive integer ticks/lots, strictly ascending by price, best first.
//   - depth: explicit K in [1,min(len(bids),len(asks))]; never clamped.
//
// Returns:
//   - *SnapshotResult: non-nil independently owned complete book on success; nil on any error.
//   - error: first detected failure, preserving sentinel identity with errors.Is.
//
// Errors:
//   - ErrNilContext, ctx.Err(): context admission, followed by cancellation at polling boundaries.
//   - ErrNilSide, ErrEmptySide, ErrLimit, ErrDepth: shape/resource admission in that order.
//   - ErrPrice, ErrVolume, ErrOrder: per-row checks, all bids before all asks.
//   - ErrCrossed: best bid is not strictly below best ask, after both complete scans.
//   - ErrOverflow: the first overflowing prefix addition, bid before ask, after crossing.
//
// Determinism:
//   - Each phase visits ranks from zero upward; shape phases inspect bid before ask.
//   - Cancellation wins when observed; no partial snapshot escapes any failure.
//
// Complexity:
//   - Time O(nb+na+depth), Space O(nb+na) for exact-length owning level arrays.
//   - At most 2 MiB of level payload plus fixed metadata and allocator overhead.
//
// Notes:
//   - Borrow both slices read-only until return, including their backing arrays.
//   - Caller mutations after return are independent; runtime OOM is not a domain error.
//   - Source synchronization, instrument, grid, depth completeness and availability are external.
//
// AI-Hints:
//   - Never truncate slices to K before Analyze when the full book must remain auditable.
//   - Never combine validation and prefix sums: a malformed later ask outranks early bid overflow.
//   - A bookTicker supplies L1, not evidence of L2; use AnalyzeL1 for an actual quote pair.
func Analyze(ctx context.Context, bids, asks []Level, depth int) (*SnapshotResult, error) {
	// Admit context and shape before reading any rank or allocating retained storage.
	if err := validateShape(ctx, bids, asks, depth); err != nil {
		return nil, err
	}
	// Check complete sides and crossing before any arithmetic can fail on a prefix.
	if err := validateBook(ctx, bids, asks); err != nil {
		return nil, err
	}
	// Delegate aggregation, ownership transfer and final cancellation to one kernel.
	return buildSnapshot(ctx, bids, asks, depth)
}

// AnalyzeL1 admits an observed best bid and best ask as a one-level book.
// It is the explicit scalar-quote facade of Analyze, not an L2 reconstruction policy.
//
// Implementation:
//   - Stage 1: place each value in its own one-element side.
//   - Stage 2: delegate to Analyze with depth one, preserving canonical admission.
//   - Stage 3: return the owning snapshot or the original error unchanged.
//
// Behavior highlights:
//   - Both counts and Depth are exactly one on success; all three rational metrics remain exact.
//
// Inputs:
//   - ctx: non-nil active context with the same contract as Analyze.
//   - bid, ask: actual best displayed levels on one instrument grid and observation cut.
//
// Returns:
//   - *SnapshotResult: independently owned L1 snapshot; nil on any failure.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrPrice, ErrVolume or ErrCrossed.
//   - Nil/empty sides, invalid depth, order errors and prefix overflow are unreachable for scalar pairs.
//
// Determinism:
//   - Exactly Analyze(ctx, []Level{bid}, []Level{ask}, 1), including polling and error precedence.
//
// Complexity:
//   - Time O(1), Space O(1); retains two levels and snapshot metadata.
//
// Notes:
//   - A scalar zero Level is invalid data, not a missing-side representation.
//
// AI-Hints:
//   - Mark L1 provenance outside this package; never use this facade to hide a damaged L2 tail.
func AnalyzeL1(ctx context.Context, bid, ask Level) (*SnapshotResult, error) {
	// Scalar inputs fix both side lengths and the only observable feature depth.
	return Analyze(ctx, []Level{bid}, []Level{ask}, 1)
}

// Metrics returns a fresh exact feature summary of the immutable snapshot.
// Every rational is independently owned by this call; no full-side scan is repeated.
//
// Implementation:
//   - Stage 1: distinguish nil and uninitialized receivers.
//   - Stage 2: derive the three rationals from stored best levels and prefix totals.
//   - Stage 3: return value metadata and the freshly allocated rationals together.
//
// Behavior highlights:
//   - Mid and WeightedMid use rank zero only; Imbalance uses the admitted depth.
//   - Wide intermediate sums, products and signed differences remain exact.
//
// Inputs:
//   - r: a snapshot published by Analyze or AnalyzeL1; nil/zero states are diagnosed.
//
// Returns:
//   - Metrics: full counts, prefix totals and three non-nil detached *big.Rat values on success.
//   - error: nil on success; otherwise a zero Metrics with nil rational pointers.
//
// Errors:
//   - ErrNilResult: nil receiver; ErrUninitialized: non-nil zero-value snapshot.
//
// Determinism:
//   - All fields derive from immutable admitted ranks and exact integer inputs.
//
// Complexity:
//   - Time O(1), Space O(1) relative to book length; bounded-width rational allocations.
//
// Notes:
//   - Concurrent reads are safe; copying the returned Metrics struct shares its pointers.
//   - Call Metrics again for separately mutable rationals; never overwrite a shared snapshot.
//
// AI-Hints:
//   - Use Counts rather than Metrics for a rank-only loop.
//   - WeightedMid is a static best-quote statistic, not a learned Markov micro-price.
func (r *SnapshotResult) Metrics() (Metrics, error) {
	// Guard private rank-zero indexing and positive denominators before the kernel.
	if err := validateResult(r); err != nil {
		return Metrics{}, err
	}
	// Fresh local arithmetic avoids sharing mutable math/big storage between readers.
	return computeMetrics(r), nil
}

// Counts returns the complete bid and ask rank extents without computing rational metrics.
// It is the inexpensive projection for consumers that traverse an admitted snapshot.
//
// Implementation:
//   - Stage 1: classify the receiver with the common access validator.
//   - Stage 2: read both private slice lengths without scanning any level.
//   - Stage 3: return the extents as scalar values.
//
// Behavior highlights:
//   - Counts are independent of the feature depth and may differ between sides.
//
// Inputs:
//   - r: immutable admitted snapshot; nil and zero receivers are rejected.
//
// Returns:
//   - bidCount, askCount: full positive side lengths, or both zero on failure.
//
// Errors:
//   - ErrNilResult, ErrUninitialized, in that order.
//
// Determinism:
//   - Both lengths are fixed at publication and unaffected by Metrics mutations.
//
// Complexity:
//   - Time O(1), Space O(1); no heap allocation on success.
//
// Notes:
//   - Concurrent readers need no lock if the shared result itself is not overwritten.
//
// AI-Hints:
//   - Iterate rank 0 through count-1; never use the feature Depth to truncate execution input.
//   - Counts certify retained shape, not source completeness or the sum of tail volumes.
func (r *SnapshotResult) Counts() (bidCount, askCount int, err error) {
	// Preserve nil/zero classification and return no usable extents on failure.
	if err := validateResult(r); err != nil {
		return 0, 0, err
	}
	// Slice headers hold the full lengths; no metrics or allocation are necessary.
	return len(r.bids), len(r.asks), nil
}

// Bid returns the bid at the requested zero-based rank by value.
// The full side is readable, including ranks outside the feature depth.
//
// Implementation:
//   - Stage 1: validate receiver before checking rank.
//   - Stage 2: bound rank against the entire stored bid slice.
//   - Stage 3: return the value-only level without exposing storage.
//
// Behavior highlights:
//   - Rank zero is the highest tick; subsequent ticks strictly decrease.
//
// Inputs:
//   - rank: zero-based index in [0,bidCount), where bidCount is returned by Counts.
//
// Returns:
//   - Level: detached positive tick and lots; zero Level on error.
//
// Errors:
//   - ErrNilResult, ErrUninitialized, ErrIndex, in that order.
//
// Determinism:
//   - Original best-to-worst rank order, with no sorting or filtering.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation on success.
//
// Notes:
//   - Concurrent reads are safe; displayed lots are not a fill guarantee.
//
// AI-Hints:
//   - Use Counts for loop bounds; never infer absence from a successful zero volume.
func (r *SnapshotResult) Bid(rank int) (Level, error) {
	// Receiver errors take priority even when rank is negative.
	if err := validateResult(r); err != nil {
		return Level{}, err
	}
	// Use the complete retained side rather than the feature depth.
	if rank < 0 || rank >= len(r.bids) {
		return Level{}, ErrIndex
	}
	// A Level has no reference-bearing fields; the return value cannot mutate the book.
	return r.bids[rank], nil
}

// Ask returns the ask at the requested zero-based rank by value.
// The full side is readable, including ranks outside the feature depth.
//
// Implementation:
//   - Stage 1: validate receiver before checking rank.
//   - Stage 2: bound rank against the entire stored ask slice.
//   - Stage 3: return the value-only level without exposing storage.
//
// Behavior highlights:
//   - Rank zero is the lowest tick; subsequent ticks strictly increase.
//
// Inputs:
//   - rank: zero-based index in [0,askCount), where askCount is returned by Counts.
//
// Returns:
//   - Level: detached positive tick and lots; zero Level on error.
//
// Errors:
//   - ErrNilResult, ErrUninitialized, ErrIndex, in that order.
//
// Determinism:
//   - Original best-to-worst rank order, with no sorting or filtering.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation on success.
//
// Notes:
//   - Concurrent reads are safe; displayed lots are not a fill guarantee.
//
// AI-Hints:
//   - Use the ask count, not the bid count or Depth, for asymmetric books.
func (r *SnapshotResult) Ask(rank int) (Level, error) {
	// Receiver errors take priority even when rank is negative.
	if err := validateResult(r); err != nil {
		return Level{}, err
	}
	// Bound the ask rank using its own full-side length.
	if rank < 0 || rank >= len(r.asks) {
		return Level{}, ErrIndex
	}
	// Return an independent scalar record instead of a pointer into the book.
	return r.asks[rank], nil
}
