// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook aggregates prefixes and publishes detached snapshots.
// This file owns checked volume accumulation, bounded copy phases and publication.
package orderbook

import (
	"context"
	"math/bits"
)

// sumPrefix checks every carry without touching the tail volume sum.
// It runs only after full structural admission and a positive best spread.
//
// Implementation: accumulate ranks [0,depth) in uint64, polling every 256 rows.
// Inputs: validated levels, positive admitted depth, active context and side label.
// Returns: exact unsigned prefix sum; zero on any error.
// Errors: ctx.Err() or ErrOverflow wrapped with the first overflowing rank.
// Determinism: ascending rank, with no saturation or arithmetic beyond the prefix.
// Complexity: O(depth) time, O(1) auxiliary space.
// AI-Hints: a carry is a refusal, not permission to truncate; the tail sum is unconstrained.
func sumPrefix(ctx context.Context, levels []Level, depth int, side string) (uint64, error) {
	// Positive admitted lots permit exact nonnegative accumulation from zero.
	var total uint64
	for i := 0; i < depth; i++ {
		// Poll at phase entry and each block boundary before reading the next lot.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		// Add64 preserves the full unsigned domain and exposes the carry explicitly.
		next, carry := bits.Add64(total, levels[i].VolumeLots, 0)
		// Never commit the wrapped low word on overflow; no partial sum escapes.
		if carry != 0 {
			return 0, levelError(side, i, ErrOverflow)
		}
		// Commit only the representable exact sum of all ranks through i.
		total = next
	}
	return total, nil
}

// cloneSide allocates only the admitted length and never retains caller memory.
// A successful copy owns the entire side, not only the feature prefix.
//
// Implementation: poll before allocation, allocate exact length, copy bounded blocks.
// Inputs: a nonempty validated side whose byte extent was checked before this call.
// Returns: independently allocated scalar level array or nil on cancellation.
// Errors: ctx.Err(); runtime allocation failure is not a recoverable domain error.
// Determinism: copy in ascending rank order, polling before each block.
// Complexity: O(n) time and 16*n bytes of output payload, O(1) auxiliary space.
// AI-Hints: do not return a subslice or a single uninterruptible full-side copy.
func cloneSide(ctx context.Context, src []Level) ([]Level, error) {
	// Check phase entry before allocating the destination.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Length and capacity equal the admitted extent; no caller backing array is retained.
	dst := make([]Level, len(src))
	for start := 0; start < len(src); start += pollInterval {
		// Poll before each bounded copy, including the final possibly short block.
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Shape admission bounds start+pollInterval; min handles the last partial block.
		end := min(start+pollInterval, len(src))
		// Scalar Level fields copy by value without deep reference traversal.
		copy(dst[start:end], src[start:end])
	}
	return dst, nil
}

// buildSnapshot aggregates both validated prefixes before copying either side.
// The result becomes observable only after complete copies and a final context poll.
//
// Implementation: bid prefix -> ask prefix -> bid copy -> ask copy -> final poll.
// Inputs: fully admitted sides, positive common depth and a valid context.
// Returns: an owning initialized result or nil on every failure path.
// Errors: ctx.Err() or ErrOverflow, retaining the first observed failure.
// Determinism: fixed phase order; no successful publication of intermediate state.
// Complexity: O(depth+nb+na) time, 16*(nb+na) bytes of owned levels plus metadata.
// Notes: failed local allocations become unreachable; reclamation is governed by Go GC.
// AI-Hints: do not allocate full sides until both prefix sums have been admitted.
func buildSnapshot(ctx context.Context, bids, asks []Level, depth int) (*SnapshotResult, error) {
	// Complete the bid prefix first so simultaneous carries have stable precedence.
	b, err := sumPrefix(ctx, bids, depth, bidSide)
	if err != nil {
		return nil, err
	}
	// The ask prefix is independently bounded; no combined uint64 sum is required.
	a, err := sumPrefix(ctx, asks, depth, askSide)
	if err != nil {
		return nil, err
	}
	// Only after all admission and arithmetic succeed do we allocate retained arrays.
	bc, err := cloneSide(ctx, bids)
	if err != nil {
		return nil, err
	}
	// Copy the complete ask side; any failure discards both local ownership candidates.
	ac, err := cloneSide(ctx, asks)
	if err != nil {
		return nil, err
	}
	// A canceled copy is unreachable from the caller; no partial result escapes.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Publish positive depth, exact totals and private complete sides in one result.
	return &SnapshotResult{bids: bc, asks: ac, depth: depth, bidLots: b, askLots: a}, nil
}
