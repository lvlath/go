// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile defines the canonical public calculation boundary and explicit coverage presets.
// This file delegates every computation to the same validated kernel without changing the grid.
package volumeprofile

import "context"

// Compute calculates an exact fixed-range executed-volume profile and value area.
// The grid is explicit and immutable for the duration of the calculation.
//
// What and why:
//   - Aggregate recorded trades into fixed price bins without bar approximation.
//   - Identify the highest-volume price interval and a contiguous coverage area.
//
// Implementation:
//   - Stage 1: validate context, options, then the mathematical upper grid endpoint.
//   - Stage 2: validate every trade price in ascending input-index order.
//   - Stage 3: allocate bins and accumulate each trade using checked uint64 sums.
//   - Stage 4: select POC and expand the contiguous area to the exact ceiling target.
//   - Stage 5: check cancellation immediately before publishing a detached result.
//
// Behavior highlights:
//   - Range is [MinTick, MinTick+Bins*TicksPerBin); boundary prices enter the upper bin.
//   - Use BinBounds with the original options for exact signed price endpoints.
//   - A zero-lot trade is not exempt from range validation.
//   - Nil and empty trades, or all-zero lots, give a non-nil no_volume result.
//   - No implicit defaults, sorting, rounding of prices or external data access.
//
// Inputs:
//   - ctx: non-nil context.Context, with cooperative cancellation.
//   - trades: caller-owned read-only slice of exact ticks and lots (nil allowed).
//   - opts: explicit validated grid and BPS; see Options.
//
// Returns:
//   - A non-nil *Result and nil error on success, even when Valid is false.
//   - Nil result on every error, including cancellation; no partial publication.
//
// Errors:
//   - ErrNilContext, then ctx.Err() at entry.
//   - ErrInvalidOption for invalid scalar options, then ErrOverflow for grid endpoint.
//   - ErrRange for the first out-of-grid price, then ErrOverflow for volume arithmetic.
//   - ctx.Err() at phase-local indices 0,1024,... and immediately before publication.
//   - Use errors.Is to classify sentinels and context failures.
//
// Determinism:
//   - Exact successful results are invariant to input permutation and lot splitting.
//   - POC ties choose the lowest index; adjacent VA ties choose left, including zeros.
//   - Validation and accumulation visit records in original order.
//
// Complexity:
//   - Time O(n+B), including a complete validation pass and one accumulation pass.
//   - Space O(B) output (at most 512 KiB of bin payload), O(1) auxiliary scratch.
//
// Notes:
//   - Independent concurrent calls may share an immutable input slice.
//   - Concurrent mutation of trades or a shared Result is unsupported.
//   - Standard context implementations must obey the context.Context contract.
//
// AI-Hints:
//   - Do not fuse price validation with accumulation: later ErrRange outranks overflow.
//   - Do not reject a wide span merely because it does not fit signed int64.
//   - Do not multiply total volume by BPS directly or replace VA with a sorted selection.
func Compute(ctx context.Context, trades []Trade, opts Options) (*Result, error) {
	// Admit context before reading grid policy or caller-owned records.
	if err := validateContext(ctx); err != nil {
		return nil, err
	}
	// Validate scalar options and the complete mathematical grid before allocation.
	g, err := validateGrid(opts)
	if err != nil {
		return nil, err
	}
	// Validate every price first so a late ErrRange cannot be hidden by volume overflow.
	if err := validatePrices(ctx, trades, g); err != nil {
		return nil, err
	}
	// Delegate checked accumulation and both analytical selections to the canonical kernel.
	result, err := compute(ctx, trades, g)
	if err != nil {
		return nil, err
	}
	// Refuse publication if cancellation became observable after the last loop poll.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil // Transfer ownership only after all stages succeed.
}

// Compute70Percent computes a fixed-grid profile using the explicit 70-percent value-area target.
// It is a convenience facade for auction reports that use StandardValueAreaBPS, not a different algorithm.
//
// Implementation:
//   - Stage 1: assemble Options from the caller's fixed grid and StandardValueAreaBPS.
//   - Stage 2: delegate every validation, accumulation and selection to Compute.
//   - Stage 3: return the complete canonical result or its unchanged error.
//
// Behavior highlights:
//   - The target is ceil(total*7000/10000); indivisible bins can cover more than 70 percent.
//   - No grid discovery, filtering, rounding of prices or implicit fallback occurs.
//
// Inputs:
//   - ctx: non-nil active context; cancellation is observed as in Compute.
//   - trades: caller-owned immutable executions in exact tick/lot units; nil is allowed.
//   - minTick: inclusive lower tick of the predetermined grid.
//   - ticksPerBin: positive bin width in ticks.
//   - bins: number of bins in [1, MaxBins].
//
// Returns:
//   - *Result: full detached profile, including the non-nil no-volume state; nil on error.
//
// Errors:
//   - Identical to Compute with ValueAreaBPS=StandardValueAreaBPS, including precedence.
//
// Determinism:
//   - Exactly Compute's input-order validation, lowest-index POC and left-neighbor VA ties.
//
// Complexity:
//   - Time O(n+B), Space O(B) output and O(1) scratch; no additional histogram or input copy.
//
// Notes:
//   - The 70-percent policy is explicitly chosen by this entry point, not inferred from the market.
//   - Caller owns grid provenance and the historical evaluation cutoff.
//
// AI-Hints:
//   - Use Compute when the target differs from 70 percent.
//   - Do not treat a coverage target as a confidence interval or trade probability.
func Compute70Percent(ctx context.Context, trades []Trade, minTick, ticksPerBin int64, bins int) (*Result, error) {
	// Preserve the caller's exact geometry; select only the coverage policy.
	return Compute(ctx, trades, Options{
		MinTick: minTick, TicksPerBin: ticksPerBin, Bins: bins,
		ValueAreaBPS: StandardValueAreaBPS,
	})
}

// ComputeFullVolume computes a fixed-grid profile whose value area contains all executed lots.
// It supports full-volume reconciliation without forcing inclusion of unused outer bins.
//
// Implementation:
//   - Stage 1: assemble Options with the caller's geometry and FullVolumeBPS.
//   - Stage 2: delegate validation and exact profile computation to Compute.
//   - Stage 3: return the canonical result or its unchanged error.
//
// Behavior highlights:
//   - For positive volume, the inclusive VA contains every nonzero bin, possibly with empty bins.
//   - POC and histogram are independent of the coverage target; ties remain left-biased.
//
// Inputs:
//   - ctx: non-nil active context, with the same cancellation contract as Compute.
//   - trades: read-only exact executions; nil or empty is admissible.
//   - minTick: inclusive lower tick of the predetermined grid.
//   - ticksPerBin: positive bin width in ticks.
//   - bins: number of bins in [1, MaxBins].
//
// Returns:
//   - *Result: detached histogram and full-volume VA, or the non-nil no-volume state.
//   - error: nil on success; every failure returns a nil result.
//
// Errors:
//   - Identical to Compute with ValueAreaBPS=FullVolumeBPS, including precedence.
//
// Determinism:
//   - The canonical adjacent-bin rule applies even when an adjacent pair is empty.
//
// Complexity:
//   - Time O(n+B), Space O(B) output and O(1) scratch; at most B-1 VA expansions.
//
// Notes:
//   - A full-volume area is not necessarily the shortest occupied span: left-on-zero ties can add empty tails.
//   - All reported lots are covered, not all intended market activity or resting orders.
//
// AI-Hints:
//   - Do not replace the expansion with first/last nonzero-bin selection; zero ties are observable.
//   - Use Compute with explicit BPS for other policies; never infer full source coverage from Valid.
func ComputeFullVolume(ctx context.Context, trades []Trade, minTick, ticksPerBin int64, bins int) (*Result, error) {
	// Select exact full-volume coverage without introducing another kernel.
	return Compute(ctx, trades, Options{
		MinTick: minTick, TicksPerBin: ticksPerBin, Bins: bins,
		ValueAreaBPS: FullVolumeBPS,
	})
}
