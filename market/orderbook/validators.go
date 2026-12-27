// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook admits inputs without allocation or silent repair.
package orderbook

import (
	"context"
	"fmt"
	"math"
)

// validateShape establishes the phase order and proves allocation arithmetic.
func validateShape(ctx context.Context, bids, asks []Level, depth int) error {
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if bids == nil {
		return fmt.Errorf("bid: %w", ErrNilSide)
	}
	if asks == nil {
		return fmt.Errorf("ask: %w", ErrNilSide)
	}
	if len(bids) == 0 {
		return fmt.Errorf("bid: %w", ErrEmptySide)
	}
	if len(asks) == 0 {
		return fmt.Errorf("ask: %w", ErrEmptySide)
	}
	// Bound each count first, then prove the combined count and byte product.
	nb, na := len(bids), len(asks)
	if nb > MaxLevels || na > MaxLevels || nb > math.MaxInt-na || nb+na > math.MaxInt/levelBytes {
		return ErrLimit
	}
	if depth < 1 || depth > nb || depth > na {
		return ErrDepth
	}
	return nil
}

// validateSide scans the entire side, polling before every bounded block.
func validateSide(ctx context.Context, levels []Level, side string, descending bool) error {
	for i, l := range levels {
		// Rank zero is also the entry check for this nonempty linear phase.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if l.PriceTick <= 0 {
			return levelError(side, i, ErrPrice)
		}
		if l.VolumeLots == 0 {
			return levelError(side, i, ErrVolume)
		}
		// Compare directly: subtraction is unnecessary and duplicates are invalid.
		if i > 0 && ((descending && levels[i-1].PriceTick <= l.PriceTick) || (!descending && levels[i-1].PriceTick >= l.PriceTick)) {
			return levelError(side, i, ErrOrder)
		}
	}
	return nil
}

// validateBook completes both scans before testing the best-price relation.
func validateBook(ctx context.Context, bids, asks []Level) error {
	if err := validateSide(ctx, bids, "bid", true); err != nil {
		return err
	}
	if err := validateSide(ctx, asks, "ask", false); err != nil {
		return err
	}
	if bids[0].PriceTick >= asks[0].PriceTick {
		return ErrCrossed
	}
	return nil
}

// validateResult distinguishes absent and uninitialized snapshots in O(1).
func validateResult(r *SnapshotResult) error {
	if r == nil {
		return ErrNilResult
	}
	if r.depth == 0 {
		return ErrUninitialized
	}
	return nil
}
