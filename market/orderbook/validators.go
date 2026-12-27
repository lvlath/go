// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook admits inputs without allocation or silent repair.
// This file fixes error precedence, resource admission and result access guards.
package orderbook

import (
	"context"
	"math"
)

// validateShape establishes the phase order and proves allocation arithmetic.
// It checks only constant-size metadata, never levels or prefix sums.
//
// Implementation: context -> nil sides -> empty sides -> limits -> feature depth.
// Inputs: borrowed side headers, explicit depth and a context obeying context.Context.
// Returns: nil only when subsequent rank indexing and level allocation are admitted.
// Errors: ErrNilContext, ctx.Err(), ErrNilSide, ErrEmptySide, ErrLimit, ErrDepth.
// Determinism: bid precedes ask inside each presence phase; no row is examined here.
// Complexity: O(1) time and space; diagnostic formatting occurs only on failure.
// AI-Hints: check both nil sides before either empty side; never compute size unchecked.
func validateShape(ctx context.Context, bids, asks []Level, depth int) error {
	// A missing context cannot be polled; its failure precedes all data errors.
	if ctx == nil {
		return ErrNilContext
	}
	// Preserve the original cancellation or deadline identity before inspecting sides.
	if err := ctx.Err(); err != nil {
		return err
	}
	// Presence is a complete phase: an omitted ask outranks an empty bid.
	if bids == nil {
		return sideError(bidSide, ErrNilSide)
	}
	if asks == nil {
		return sideError(askSide, ErrNilSide)
	}
	// Only after both sides are present do we test whether each has a best level.
	if len(bids) == 0 {
		return sideError(bidSide, ErrEmptySide)
	}
	if len(asks) == 0 {
		return sideError(askSide, ErrEmptySide)
	}
	// Bound each count first, then prove the combined count and byte product.
	// Short-circuit evaluation prevents the addition until its int range is proven.
	nb, na := len(bids), len(asks)
	if nb > MaxLevels || na > MaxLevels || nb > math.MaxInt-na || nb+na > math.MaxInt/levelBytes {
		return ErrLimit
	}
	// The requested prefix must exist on both sides; no implicit clamping is allowed.
	if depth < 1 || depth > nb || depth > na {
		return ErrDepth
	}
	return nil
}

// validateSide scans the entire side, polling before every bounded block.
// Price, volume and order checks are separate from volume aggregation.
//
// Implementation: poll at rank zero and each 256-rank boundary, then check each row.
// Inputs: admitted nonempty side, its diagnostic label and direction of strict order.
// Returns: nil only when every row, including the tail, is valid.
// Errors: ctx.Err(), ErrPrice, ErrVolume or ErrOrder at the first detected failure.
// Determinism: increasing original rank; price before lots before adjacent order.
// Complexity: O(n) time, O(1) auxiliary space; no sorting or allocation on success.
// AI-Hints: validate the full slice, never levels[:depth]; duplicates are not mergeable.
func validateSide(ctx context.Context, levels []Level, side string, descending bool) error {
	for i, l := range levels {
		// Rank zero is also the entry check for this nonempty linear phase.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Check the coordinate before interpreting displayed quantity or ordering.
		if l.PriceTick <= 0 {
			return levelError(side, i, ErrPrice)
		}
		// Zero lots are invalid in a materialized snapshot, even outside the prefix.
		if l.VolumeLots == 0 {
			return levelError(side, i, ErrVolume)
		}
		// Compare directly: subtraction is unnecessary and duplicates are invalid.
		// Rank zero has no predecessor; later rows must move away from the best price.
		if i > 0 && ((descending && levels[i-1].PriceTick <= l.PriceTick) || (!descending && levels[i-1].PriceTick >= l.PriceTick)) {
			return levelError(side, i, ErrOrder)
		}
	}
	return nil
}

// validateBook completes both scans before testing the best-price relation.
// No numerical prefix failure can mask an invalid row or crossing.
//
// Implementation: scan descending bids, scan ascending asks, compare rank-zero ticks.
// Inputs: nonempty shape-admitted sides and active context; arrays remain read-only.
// Returns: nil only for two individually valid sides with a strictly positive spread.
// Errors: scan errors in bid/ask order, then ErrCrossed for locked or crossed quotes.
// Determinism: no side interleaving, no repair and no rank reordering.
// Complexity: O(nb+na) time and O(1) auxiliary space.
// AI-Hints: check the best-price relation before subtracting ticks or summing lots.
func validateBook(ctx context.Context, bids, asks []Level) error {
	// All bid rows outrank all ask rows in the structural failure protocol.
	if err := validateSide(ctx, bids, bidSide, true); err != nil {
		return err
	}
	// A malformed ask tail must fail before any bid-prefix arithmetic takes place.
	if err := validateSide(ctx, asks, askSide, false); err != nil {
		return err
	}
	// Both best ticks are now positive; a<=b is invalid, including locked quotes.
	if bids[0].PriceTick >= asks[0].PriceTick {
		return ErrCrossed
	}
	return nil
}

// validateResult distinguishes absent and uninitialized snapshots in O(1).
// It relies on private state established by the sole canonical publisher.
//
// Implementation: compare receiver first, then the positive-depth initialization marker.
// Inputs: any *SnapshotResult, including nil and the zero value.
// Returns: nil only for a published initialized result.
// Errors: ErrNilResult, then ErrUninitialized; rank validation belongs to the accessor.
// Determinism: constant-time checks independent of the requested rank and stored size.
// Complexity: O(1) time and space without allocation.
// AI-Hints: do not revalidate all levels on access or conflate zero value with nil.
func validateResult(r *SnapshotResult) error {
	// Never dereference an absent pointer, even for metadata-only access.
	if r.IsNil() {
		return ErrNilResult
	}
	// Analyze only publishes positive depth; an ordinary zero value has depth zero.
	if r.depth == 0 {
		return ErrUninitialized
	}
	return nil
}
