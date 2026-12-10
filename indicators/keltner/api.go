// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner exposes the canonical batch calculation and explicit convenience facades.
// This file selects caller policy without introducing a second numerical pipeline.
package keltner

import (
	"context"

	"github.com/lvlath/go/indicators/ema"
)

const (
	classicMeanPeriod = 20  // EMA horizon in observations for the named 20/10/2 preset.
	classicATRPeriod  = 10  // Wilder ATR horizon for the same preset; not the EMA period.
	classicMultiplier = 2.0 // Half-width in ATR units, not full channel width.
)

// Compute composes the public EMA and Wilder ATR histories into Keltner bands.
// All three channels share a readiness mask and are published atomically; each
// band is rounded once from the already published binary64 dependency values.
//
// Implementation:
//   - Stage 1: Validate context, options, shape, capacity, finite prices and geometry.
//   - Stage 2: Delegate EMA and ATR in that order, checking cancellation between stages.
//   - Stage 3: Intersect readiness masks, assemble bands by fused multiply-add and publish.
//
// Behavior highlights:
//   - No implicit defaults; periods beyond history length are allowed.
//   - Invalid indexes retain positive zero in every numerical channel.
//   - A required TR overflow fails the entire call even during Keltner warmup.
//
// Inputs:
//   - ctx: non-nil context, checked at least every 1024 observations per local pass.
//   - high, low, closePrices: aligned, caller-owned finite prices in the same units,
//     with low <= close <= high; signed prices and both zero signs are admitted.
//   - opts: explicit periods, positive finite multiplier and EMA seed policy.
//
// Returns:
//   - *Result: detached aligned channels and mask, including non-nil empty slices
//     for an empty history; nil on every error, never a partially usable result.
//   - error: nil on success; use errors.Is to classify failures.
//
// Errors:
//   - ErrNilContext or ctx.Err(): context admission, polling or final publication.
//   - ErrInvalidOption: periods, multiplier or seed policy are invalid.
//   - ErrNilInput: a nil channel in a history with at least one nonempty channel.
//   - ErrShape: incompatible lengths of non-nil channels.
//   - ErrOverflow: combined payload size, required dependency range/output or final band.
//   - ErrNonFinite: any input price is NaN or infinity, including during warmup.
//   - ErrBar: finite candle geometry violates low <= close <= high.
//   - Dependency overflow preserves both the local category and original cause.
//
// Determinism:
//   - Each validation pass and the assembly visit indexes in ascending order.
//   - All finite checks precede geometry; rounding uses nearest-even FMA.
//
// Complexity:
//   - Time O(n), Space O(n), including public batch dependencies and output allocation.
//   - Three float64 channels and one mask own 25*n bytes of slice payload.
//
// Notes:
//   - Inputs are read-only during the call; no caller data is retained.
//   - Independent calls may share immutable inputs; concurrent mutation requires synchronization.
//   - Cancellation after the last successful context check cannot revoke publication.
//
// AI-Hints:
//   - Never expose EMA before ATR is ready or replace FMA with a rounded width.
//   - Read Valid before using any channel; a valid zero is not missing data.
//   - Squeeze, breakout interpretation and bar-availability policy belong to callers.
func Compute(ctx context.Context, high, low, closePrices []float64, opts Options) (*Result, error) {
	// Establish the entire input contract before either dependency reads the history.
	if err := validate(ctx, high, low, closePrices, opts); err != nil {
		return nil, err // Do not allocate or publish an artifact on admission failure.
	}
	return compose(ctx, high, low, closePrices, opts) // Transfer ownership only on full success.
}

// ComputeSMA selects an exact SMA seed for the EMA centerline.
// It is useful for reproducible complete-prefix initialization of two independent horizons.
//
// Implementation:
//   - Stage 1: Bind the named EMA seed, preserving both explicit periods and multiplier.
//   - Stage 2: Delegate validation, dependencies, assembly and publication to Compute.
//
// Behavior highlights:
//   - First valid index is max(meanPeriod-1, atrPeriod-1), if present in the history.
//   - No period or multiplier is inferred, and no channel is discarded.
//
// Inputs:
//   - ctx: active non-nil context.
//   - high, low, closePrices: aligned, finite read-only candles in identical units.
//   - meanPeriod: EMA count in [1, MaxInt-1]; atrPeriod: Wilder count in [1, MaxInt].
//   - multiplier: finite positive half-width in ATR units.
//
// Returns:
//   - *Result: the same detached three bands and shared mask as Compute; nil on error.
//
// Errors:
//   - Exactly the categories, precedence and dependency identities of Compute.
//
// Determinism:
//   - Bit-equivalent to Compute with Seed=SeedSMA and the supplied parameters.
//
// Complexity:
//   - Time O(n), Space O(n); no additional history allocation by the wrapper.
//
// Notes:
//   - Readiness is not evidence of statistical convergence or data availability.
//   - No input mutation, partial output or hidden default is introduced.
//
// AI-Hints:
//   - Match the EMA seed when comparing historical replays; always inspect Valid.
//   - The ATR seed and period remain independent of the EMA seed policy.
func ComputeSMA(ctx context.Context, high, low, closePrices []float64, meanPeriod, atrPeriod int, multiplier float64) (*Result, error) {
	return Compute(ctx, high, low, closePrices, Options{
		MeanPeriod: meanPeriod,  // Preserve the caller's trend horizon.
		ATRPeriod:  atrPeriod,   // Preserve the caller's range horizon.
		Multiplier: multiplier,  // Forward the exact represented binary64 multiplier.
		Seed:       ema.SeedSMA, // Bind only the named initialization policy.
	})
}

// ComputeFirst initializes the EMA centerline from the first close.
// It removes EMA seed latency but never bypasses Wilder ATR warmup.
//
// Implementation:
//   - Stage 1: Bind the named EMA seed, preserving both explicit periods and multiplier.
//   - Stage 2: Delegate validation, dependencies, assembly and publication to Compute.
//
// Behavior highlights:
//   - First valid index is atrPeriod-1, if present in the history.
//   - No period or multiplier is inferred, and no channel is discarded.
//
// Inputs:
//   - ctx: active non-nil context.
//   - high, low, closePrices: aligned, finite read-only candles in identical units.
//   - meanPeriod: EMA count in [1, MaxInt-1]; atrPeriod: Wilder count in [1, MaxInt].
//   - multiplier: finite positive half-width in ATR units.
//
// Returns:
//   - *Result: the same detached three bands and shared mask as Compute; nil on error.
//
// Errors:
//   - Exactly the categories, precedence and dependency identities of Compute.
//
// Determinism:
//   - Bit-equivalent to Compute with Seed=SeedFirst and the supplied parameters.
//
// Complexity:
//   - Time O(n), Space O(n); no additional history allocation by the wrapper.
//
// Notes:
//   - Readiness is not evidence of statistical convergence or data availability.
//   - No input mutation, partial output or hidden default is introduced.
//
// AI-Hints:
//   - Match the EMA seed when comparing historical replays; always inspect Valid.
//   - The ATR seed and period remain independent of the EMA seed policy.
func ComputeFirst(ctx context.Context, high, low, closePrices []float64, meanPeriod, atrPeriod int, multiplier float64) (*Result, error) {
	return Compute(ctx, high, low, closePrices, Options{
		MeanPeriod: meanPeriod,    // Preserve the caller's trend horizon.
		ATRPeriod:  atrPeriod,     // Preserve the caller's range horizon.
		Multiplier: multiplier,    // Forward the exact represented binary64 multiplier.
		Seed:       ema.SeedFirst, // Bind only the named initialization policy.
	})
}

// ComputeClassic selects the explicit 20-period EMA, 10-period Wilder ATR and
// two-ATR half-width preset with SMA initialization. Other Keltner conventions
// exist; this named preset is not an implicit default of Compute.
//
// Implementation:
//   - Stage 1: Bind the fixed 20/10/2/SMA configuration.
//   - Stage 2: Delegate to Compute and return its result without modification.
//
// Behavior highlights:
//   - The first jointly valid index is 19, if the history reaches it.
//   - Short and empty histories remain successful with unavailable or empty channels.
//
// Inputs:
//   - ctx: active non-nil context.
//   - high, low, closePrices: aligned finite read-only candles in identical units.
//
// Returns:
//   - *Result: the canonical detached artifact, or nil on every error.
//
// Errors:
//   - Same input, cancellation and arithmetic categories as Compute with this preset.
//
// Determinism:
//   - Bit-equivalent to the explicit 20/10/2/SMA configuration of Compute.
//
// Complexity:
//   - Time O(n), Space O(n); no additional history allocation by the wrapper.
//
// Notes:
//   - This is one modern EMA/Wilder configuration, not the original typical-price channel.
//   - The preset does not select a time frame, asset, or decision threshold.
//
// AI-Hints:
//   - Use Compute or ComputeSMA when matching another vendor's periods or multiplier.
//   - Do not turn Options{} into this preset or assume 20/20/2 is equivalent.
func ComputeClassic(ctx context.Context, high, low, closePrices []float64) (*Result, error) {
	return Compute(ctx, high, low, closePrices, Options{
		MeanPeriod: classicMeanPeriod, // Explicit trend horizon.
		ATRPeriod:  classicATRPeriod,  // Independent volatility horizon.
		Multiplier: classicMultiplier, // Explicit half-width scale.
		Seed:       ema.SeedSMA,       // Use complete-prefix EMA initialization.
	})
}
