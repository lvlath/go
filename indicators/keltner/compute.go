// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner composes the public EMA and Wilder ATR batch calculations.
// This file owns stage ordering, mask intersection, fused bands and publication.
package keltner

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/atr"
	"github.com/lvlath/go/indicators/ema"
)

// dependencyError preserves the dependency failure and, for arithmetic overflow,
// adds the corresponding Keltner category. Admission failures are already ruled
// out for valid immutable histories by validate and the public dependency contracts.
//
// Implementation:
//   - Stage 1: Match the two reachable dependency overflow sentinels using errors.Is.
//   - Stage 2: Wrap overflow with both identities, otherwise preserve the original cause.
//
// Complexity:
//   - Time/Space O(1) for the fixed-depth dependency chains; allocation only on error.
//
// AI-Hints:
//   - Do not discard atr.ErrOverflow when returning keltner.ErrOverflow.
//   - Do not classify failures by message text or collapse cancellation into overflow.
func dependencyError(stage string, err error) error {
	if errors.Is(err, ema.ErrOverflow) || errors.Is(err, atr.ErrOverflow) {
		return fmt.Errorf("%s: %w: %w", stage, ErrOverflow, err) // Preserve both layers.
	}
	return fmt.Errorf("%s: %w", stage, err) // Retain context identity and unexpected causes.
}

// compose runs the public dependency stages in fixed order after admission.
// It never computes its own EMA, True Range or Wilder recurrence and holds no
// package state. Empty history requires no dependency allocation or calculation.
//
// Implementation:
//   - Stage 1: Allocate an empty artifact or call ema.Compute with the exact caller policy.
//   - Stage 2: Check context and call atr.Compute with the independent range period.
//   - Stage 3: Check context, delegate band assembly and return only complete output.
//
// Inputs: validated context, aligned finite immutable candles and admitted options.
// Returns: caller-owned *Result, or nil with the classified failure.
// Errors: dependency overflow (both identities), context errors, band overflow.
// Determinism: EMA precedes ATR; no speculative execution or shared mutable state.
// Complexity: Time O(n), Space O(n) including temporary dependency channels.
// AI-Hints: do not skip ATR merely because every final mask would be false;
// a required TR may still overflow during a short history.
func compose(ctx context.Context, high, low, closePrices []float64, opts Options) (*Result, error) {
	if len(closePrices) == 0 {
		// The final admission check has succeeded; return non-nil empty slices.
		return &Result{Middle: []float64{}, Upper: []float64{}, Lower: []float64{}, Valid: []bool{}}, nil
	}
	// Stage 1: preserve the exact EMA policy and its public output rounding.
	e, err := ema.Compute(ctx, closePrices, ema.Options{Period: opts.MeanPeriod, Seed: opts.Seed})
	if err != nil {
		return nil, dependencyError("EMA", err) // Stop before starting ATR.
	}
	if err = ctx.Err(); err != nil {
		return nil, err // Cancellation between stages must not start another dependency.
	}
	// Stage 2: compute the public Wilder ATR, including all required True Ranges.
	a, err := atr.Compute(ctx, high, low, closePrices, atr.Options{Period: opts.ATRPeriod})
	if err != nil {
		return nil, dependencyError("ATR", err) // Discard the private EMA artifact too.
	}
	if err = ctx.Err(); err != nil {
		return nil, err // Do not allocate Keltner output after observed cancellation.
	}
	// Stage 3: both dependencies own complete aligned histories; assemble privately.
	return assemble(ctx, e, a, opts.Multiplier)
}

// assemble intersects dependency masks and computes independently rounded bands.
// It consumes the already rounded EMA and ATR, not unrounded hidden states.
//
// Implementation:
//   - Stage 1: Allocate four independent zero-initialized aligned channels.
//   - Stage 2: Visit rows in ascending order; populate only jointly ready indexes.
//   - Stage 3: Check context immediately before transferring ownership.
//
// Inputs: successful aligned dependency results; finite positive multiplier.
// Returns: fully detached Result, or nil if any required band fails or context cancels.
// Errors: ErrOverflow for a non-finite rounded band; ctx.Err() during polling.
// Determinism: nearest-even FMA of represented operands, with no rounded width.
// Complexity: Time O(n), Space O(n) output and O(1) local arithmetic workspace.
// AI-Hints: copying the EMA slice would leak its early values; separately rounding
// the width changes cancellation and subnormal results even without overflow.
func assemble(ctx context.Context, e *ema.Result, a *atr.Result, multiplier float64) (*Result, error) {
	n := len(e.Values) // Public dependencies preserve the admitted input length.
	r := &Result{
		Middle: make([]float64, n), // Never expose the dependency backing array.
		Upper:  make([]float64, n), // Independent upper-band storage.
		Lower:  make([]float64, n), // Independent lower-band storage.
		Valid:  make([]bool, n),    // False by default until a complete row is ready.
	}
	for i, middle := range e.Values {
		if i&pollMask == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err // Drop any privately assembled prefix.
			}
		}
		if !e.Valid[i] || !a.Valid[i] {
			continue // All three payloads remain +0; no premature centerline publication.
		}
		// FMA rounds the exact product-plus-sum once, avoiding a rounded width.
		upper := math.FMA(multiplier, a.ATR[i], middle)
		lower := math.FMA(-multiplier, a.ATR[i], middle)
		if !finite(upper) || !finite(lower) {
			return nil, fmt.Errorf(barErrorFormat, i, ErrOverflow) // Never return a partial channel.
		}
		// Publish the private row only after both numerical bands have passed.
		r.Middle[i], r.Upper[i], r.Lower[i], r.Valid[i] = middle, upper, lower, true
	}
	if err := ctx.Err(); err != nil {
		return nil, err // A completed private artifact is still discarded on cancellation.
	}
	return r, nil // No dependency slice or state is retained by Result.
}
