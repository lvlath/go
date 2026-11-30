// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile validates context, explicit grid policy and every recorded execution price.
// This file fixes error precedence before allocating the output histogram.
package volumeprofile

import (
	"context"
	"fmt"
	"math/bits"
)

// validateContext admits the context before reading options or execution data.
// Nil interface and an already canceled valid context are distinct failure classes.
// Implementation: reject nil; otherwise return the current context error unchanged.
// Inputs: ctx is a context.Context interface, possibly nil.
// Returns: nil for an active context; Errors: ErrNilContext or ctx.Err().
// Complexity: Time O(1), Space O(1) for standard context implementations.
// Notes: custom contexts must obey context.Context; no reflection-based typed-nil probing.
// AI-Hints: never substitute context.Background for a nil context.
func validateContext(ctx context.Context) error {
	if ctx == nil { // Reject a missing context rather than silently disabling cancellation.
		return ErrNilContext
	}
	return ctx.Err() // Preserve the original cancellation/deadline error.
}

// validateGrid admits the complete explicit price-grid and value-area policy.
// It checks the representability of the mathematical endpoint, not the signed intermediate span.
//
// Implementation:
//   - Stage 1: validate positive width, bounded bin count and coverage BPS in that order.
//   - Stage 2: calculate the full unsigned span with bits.Mul64 and add it to the biased origin.
//   - Stage 3: reject a nonzero high word or endpoint carry; return frozen grid values otherwise.
//
// Behavior highlights:
//   - A span exceeding MaxInt64 is legal when the negative origin makes the endpoint representable.
//   - The full product is retained until the endpoint admission decision; no signed span is formed.
//
// Inputs:
//   - opts: explicit value-copy Options; every scalar must be admissible.
//
// Returns:
//   - grid: admitted geometry and BPS, or the zero grid on failure.
//
// Errors:
//   - ErrInvalidOption: invalid width, Bins or BPS, in that order.
//   - ErrOverflow: mathematical exclusive upper tick does not fit int64.
//
// Determinism:
//   - Fixed scalar-check order and exact integer arithmetic; no observation-dependent policies.
//
// Complexity:
//   - Time O(1), Space O(1); no bin or input allocation on admission.
//
// AI-Hints:
//   - Do not calculate int64(Bins)*TicksPerBin or reject spans solely for exceeding MaxInt64.
//   - Validate before allocation or converting potentially negative options to unsigned values.
func validateGrid(opts Options) (grid, error) {
	// Stage 1: freeze and admit scalar values before any unsigned conversions.
	ticksPerBin, bins, bps := opts.TicksPerBin, opts.Bins, opts.ValueAreaBPS
	if ticksPerBin < 1 { // A zero or negative width cannot define uniform price intervals.
		return grid{}, fmt.Errorf("TicksPerBin=%d: %w", ticksPerBin, ErrInvalidOption)
	}
	if bins < 1 || bins > MaxBins { // Bound output allocation independently of trade count.
		return grid{}, fmt.Errorf("Bins=%d: %w", bins, ErrInvalidOption)
	}
	if bps < 1 || bps > FullVolumeBPS { // Require a positive target no larger than total.
		return grid{}, fmt.Errorf("ValueAreaBPS=%d: %w", bps, ErrInvalidOption)
	}

	// Stage 2: form the full mathematical span in unsigned coordinates.
	width := uint64(ticksPerBin)                // The preceding domain check proves positivity.
	lower := tickKey(opts.MinTick)              // Signed origin mapped to its exact ordered key.
	hi, span := bits.Mul64(uint64(bins), width) // Preserve the high word; do not narrow to int64.
	upper, carry := bits.Add64(lower, span, 0)  // Endpoint admission is equivalent to no carry.
	// Stage 3: any high word or carry means even the biased upper endpoint exceeds MaxUint64.
	if hi != 0 || carry != 0 {
		return grid{}, fmt.Errorf("exclusive upper tick: %w", ErrOverflow)
	}
	// Publish only admitted immutable geometry and the positive coverage numerator.
	return grid{lower: lower, upper: upper, width: width, bins: bins, bps: uint64(bps)}, nil
}

// poll observes context errors at phase-local index zero and every pollInterval iterations.
// Independent phases restart their counter; even short nonempty scans observe cancellation.
// Inputs: admitted ctx and nonnegative phase-local loop index.
// Returns: ctx.Err() at a polling boundary, nil otherwise; no errors are wrapped.
// Determinism: fixed index cadence, independent of trade volumes and price distribution.
// Complexity: Time O(1), Space O(1) with standard contexts.
// AI-Hints: retain the separate final publication check, including empty inputs.
func poll(ctx context.Context, i int) error {
	if i%pollInterval == 0 { // Fixed cadence includes the first iteration of every phase.
		return ctx.Err()
	}
	return nil
}

// validatePrices admits every execution coordinate before accumulation or histogram allocation.
// It establishes the global price-error precedence independently of the lot values.
// Implementation: scan original indices, poll context, reject the first out-of-grid price.
// Inputs: admitted ctx, read-only trades (nil allowed), and an admitted grid.
// Returns: nil after complete admission; Errors: ctx.Err() or wrapped ErrRange with record index.
// Determinism: original input order, including zero-lot records; no sorting or mutation.
// Complexity: Time O(n), Space O(1); no materialized indices or input copy.
// AI-Hints: a late invalid zero-lot row must outrank overflow in an earlier prefix.
func validatePrices(ctx context.Context, trades []Trade, g grid) error {
	// No volume inspection here: price-error precedence is independent of the lot count.
	for i, trade := range trades {
		if err := poll(ctx, i); err != nil {
			return err
		}
		if !g.contains(trade.PriceTick) { // Reject either endpoint violation even when lots are zero.
			return fmt.Errorf("trade[%d] PriceTick=%d: %w", i, trade.PriceTick, ErrRange)
		}
	}
	return nil
}
