// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook aggregates prefixes and publishes detached snapshots.
package orderbook

import (
	"context"
	"math/bits"
)

// sumPrefix checks every carry without touching the tail volume sum.
func sumPrefix(ctx context.Context, levels []Level, depth int, side string) (uint64, error) {
	var total uint64
	for i := 0; i < depth; i++ {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		// Add64 preserves the full unsigned domain and exposes the carry explicitly.
		next, carry := bits.Add64(total, levels[i].VolumeLots, 0)
		if carry != 0 {
			return 0, levelError(side, i, ErrOverflow)
		}
		total = next
	}
	return total, nil
}

// cloneSide allocates only the admitted length and never retains caller memory.
func cloneSide(ctx context.Context, src []Level) ([]Level, error) {
	// Check phase entry before allocating the destination.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dst := make([]Level, len(src))
	for start := 0; start < len(src); start += pollInterval {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(start+pollInterval, len(src))
		copy(dst[start:end], src[start:end])
	}
	return dst, nil
}

// buildSnapshot aggregates both validated prefixes before copying either side.
func buildSnapshot(ctx context.Context, bids, asks []Level, depth int) (*SnapshotResult, error) {
	b, err := sumPrefix(ctx, bids, depth, "bid")
	if err != nil {
		return nil, err
	}
	a, err := sumPrefix(ctx, asks, depth, "ask")
	if err != nil {
		return nil, err
	}
	bc, err := cloneSide(ctx, bids)
	if err != nil {
		return nil, err
	}
	ac, err := cloneSide(ctx, asks)
	if err != nil {
		return nil, err
	}
	// A canceled copy is unreachable from the caller; no partial result escapes.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &SnapshotResult{bids: bc, asks: ac, depth: depth, bidLots: b, askLots: a}, nil
}
