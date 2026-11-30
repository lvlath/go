// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile assembles detached exact execution-volume results.
// This file owns checked accumulation and publication of the histogram and value-area metadata.
package volumeprofile

import (
	"context"
	"fmt"
	"math/bits"
)

// accumulate constructs a detached bin vector from fully admitted executions.
// It preserves exact lot conservation and never publishes a partially accumulated histogram.
//
// Implementation:
//   - Stage 1: allocate the validated number of bins and initialize the exact total to zero.
//   - Stage 2: poll context, project each admitted price and calculate both checked additions.
//   - Stage 3: commit the bin and total together only after both carries are clear.
//
// Behavior highlights:
//   - Every price has already been range-checked; zero-lot records follow the same projection.
//   - A bin sum is bounded by the total, but both carries document the mandatory result domains.
//
// Inputs:
//   - ctx: previously admitted context; cancellation is checked throughout the pass.
//   - trades: immutable, fully price-validated execution records in exact units.
//   - g: validated grid with bounded bins and positive width.
//
// Returns:
//   - volumes: a fresh length-B slice, including when trades is empty.
//   - total: exact sum of all admitted lots; nil slice and zero total on any failure.
//
// Errors:
//   - ErrOverflow: a mandatory uint64 addition produces a carry; includes the trade index.
//   - ctx.Err(): cancellation or deadline observed before a loop iteration.
//
// Determinism:
//   - Original input order for errors, exact nonnegative addition for permutation-invariant results.
//
// Complexity:
//   - Time O(n+B) including zero initialization; Space O(B) output and O(1) scratch.
//
// Notes:
//   - The returned vector is local to this call; no mutable package state or input alias is retained.
//
// AI-Hints:
//   - Do not move price admission here: a later invalid price must outrank arithmetic overflow.
//   - Never commit a wrapped addition or use saturation to publish a partial result.
func accumulate(ctx context.Context, trades []Trade, g grid) ([]uint64, uint64, error) {
	// Allocate exactly the admitted number of bins; zero initialization costs O(B).
	volumes := make([]uint64, g.bins)
	var total uint64 // Nonnegative exact total of all committed input records.
	// Visit each admitted record once; do not reorder diagnostics or retain input.
	for i, trade := range trades {
		// Bound cooperative cancellation latency without polling on every record.
		if err := poll(ctx, i); err != nil {
			return nil, 0, err
		}
		k := g.index(trade.PriceTick) // Prevalidated price makes the unsigned index safe.
		// Compute both candidate sums before changing the accumulator state.
		nextTotal, totalCarry := bits.Add64(total, trade.VolumeLots, 0)
		nextBin, binCarry := bits.Add64(volumes[k], trade.VolumeLots, 0) // Exact bin candidate.
		// Any carry invalidates the mandatory uint64 report; do not commit either sum.
		if totalCarry|binCarry != 0 {
			return nil, 0, fmt.Errorf("trade[%d] volume: %w", i, ErrOverflow)
		}
		total, volumes[k] = nextTotal, nextBin // Commit a conservation-preserving pair.
	}
	return volumes, total, nil // Transfer the local histogram to result assembly.
}

// compute assembles the canonical result on an already admitted grid and execution slice.
// It separates the undefined no-volume state from the positive-volume analytical selections.
//
// Implementation:
//   - Stage 1: accumulate a detached exact histogram and total using checked additions.
//   - Stage 2: initialize the no-volume result and return it locally if the total is zero.
//   - Stage 3: for positive volume, select POC, compute the exact target and expand VA.
//   - Stage 4: publish all positive-volume metadata together to the facade.
//
// Behavior highlights:
//   - No-volume results retain all B bins and three undefined indices.
//   - POC and VA have one canonical implementation regardless of the public entry point.
//
// Inputs:
//   - ctx: admitted context; trades: read-only, price-admitted executions; g: validated grid.
//
// Returns:
//   - *Result: detached complete profile, or nil on any error; the facade checks context again.
//
// Errors:
//   - ErrOverflow from accumulate; ctx.Err() from accumulation, POC scan or VA expansion.
//
// Determinism:
//   - Exact volume sums, ascending POC scan and left-neighbor VA ties, including zero ties.
//
// Complexity:
//   - Time O(n+B), Space O(B) output and O(1) scratch; the vector is not copied at publication.
//
// Notes:
//   - No partially populated result escapes if any analytical phase fails.
//
// AI-Hints:
//   - Do not skip no-volume histogram allocation or mark it as a valid price reference.
//   - Never replace the exact VA kernel with a separate full-volume shortcut.
func compute(ctx context.Context, trades []Trade, g grid) (*Result, error) {
	// Stage 1: create the only histogram allocation and validate all arithmetic.
	volumes, total, err := accumulate(ctx, trades, g)
	if err != nil {
		return nil, err
	}
	// Stage 2: initialize the explicit undefined state; no-volume still owns its bins.
	result := &Result{
		BinVolumes: volumes, TotalVolume: total,
		POC: undefinedBin, VAL: undefinedBin, VAH: undefinedBin,
		Reason: ReasonNoVolume, MethodID: MethodTradeBinsV1,
	}
	if total == 0 { // A zero histogram has no mathematically meaningful POC or VA.
		return result, nil
	}

	// Stage 3: choose the canonical maximum and expand using the exact ceiling target.
	poc, err := findPOC(ctx, volumes)
	if err != nil {
		return nil, err
	}
	lo, hi, err := expandValueArea(ctx, volumes, poc, targetVolume(total, g.bps)) // Inclusive indices.
	if err != nil {
		return nil, err
	}
	// Stage 4: commit all mutually dependent metadata only after the analytical phases succeed.
	result.POC, result.VAL, result.VAH = poc, lo, hi
	result.Valid, result.Reason = true, "" // Clear the no-volume status only for positive total.
	return result, nil
}
