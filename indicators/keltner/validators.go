// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner validates the complete caller-owned candle history before composition.
// This file owns boundary precedence, allocation admission and cancellation cadence.
package keltner

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/ema"
)

const (
	barErrorFormat     = "bar %d: %w"                                           // Indexed diagnostic; sentinel identity remains the protocol.
	pollMask           = 1023                                                   // Power-of-two interval minus one; poll at indexes 0, 1024, ... .
	floatBytes         = 8                                                      // binary64 payload size, excluding headers and allocator rounding.
	maskBytes          = 1                                                      // bool slice element size in the Go runtime.
	emaPayloadBytes    = floatBytes + maskBytes                                 // Values and Valid.
	atrPayloadBytes    = 2*floatBytes + maskBytes                               // TR, ATR and Valid.
	resultPayloadBytes = 3*floatBytes + maskBytes                               // Middle, Upper, Lower and Valid.
	payloadBytes       = emaPayloadBytes + atrPayloadBytes + resultPayloadBytes // Combined live slice payload per bar.
)

// finite reports whether x belongs to the finite binary64 domain.
// Both signs, both zero signs and subnormal values are admitted.
//
// Implementation:
//   - Stage 1: Exclude NaN, which has no total price ordering.
//   - Stage 2: Exclude either infinity, which is not an admitted price or band.
//
// Inputs: any float64; Returns: true exactly for finite represented values.
// Errors: none; Determinism: pure binary64 classification.
// Complexity: Time O(1), Space O(1).
// AI-Hints: a zero value, including negative zero, is not a non-finite value.
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) // Reject only non-finite values.
}

// validateOptions admits only explicitly configured dependency-compatible options.
// It checks integer bounds before EMA forms Period+1.
//
// Implementation:
//   - Stage 1: Validate independent observation counts against integer domains.
//   - Stage 2: Validate the width multiplier and the typed seed policy.
//
// Inputs: scalar Options copied by value; Returns: nil only on admitted policy.
// Errors: ErrInvalidOption; Determinism: fixed period, multiplier and seed checks.
// Complexity: Time O(1), Space O(1); no history or allocation is inspected.
// AI-Hints: a zero-valued Options never selects a preset; validate even for empty input.
func validateOptions(opts Options) error {
	if opts.MeanPeriod < 1 || opts.MeanPeriod == math.MaxInt || opts.ATRPeriod < 1 {
		return ErrInvalidOption // EMA needs a representable P+1; ATR does not.
	}
	if !finite(opts.Multiplier) || opts.Multiplier <= 0 {
		return ErrInvalidOption // Width is a strictly positive finite scale.
	}
	if opts.Seed != ema.SeedSMA && opts.Seed != ema.SeedFirst {
		return ErrInvalidOption // No conversion or fallback for unknown enum values.
	}
	return nil
}

// validateShape distinguishes an absent channel from a non-nil length mismatch.
// Empty histories admit any combination of nil and non-nil zero-length slices.
//
// Implementation:
//   - Stage 1: Detect any observations and require all channels when nonempty.
//   - Stage 2: Compare lengths without reading numerical contents.
//
// Inputs: three slice headers, no ownership transfer; Returns: nil on aligned shape.
// Errors: ErrNilInput precedes ErrShape.
// Determinism: fixed H/L/C length admission; no traversal or sorting.
// AI-Hints: never treat a nil channel in nonempty history as a zero-filled channel.
// Complexity: Time O(1), Space O(1); only slice headers are inspected.
func validateShape(high, low, closePrices []float64) error {
	nonempty := len(high) != 0 || len(low) != 0 || len(closePrices) != 0
	if nonempty && (high == nil || low == nil || closePrices == nil) {
		return ErrNilInput // A required channel is missing, not merely short.
	}
	if len(high) != len(closePrices) || len(low) != len(closePrices) {
		return ErrShape // Never truncate a history to its shortest channel.
	}
	return nil
}

// validateFinite checks all aligned prices before any candle comparison.
// This separate pass ensures a later non-finite value wins over an earlier bad
// candle geometry. It assumes validateShape succeeded and reads in index order.
//
// Implementation:
//   - Stage 1: Poll context at the start of each fixed-size block.
//   - Stage 2: Inspect close, high and low values for finiteness.
//
// Inputs: active context and aligned read-only candles; Returns: nil on finite history.
// Errors: ErrNonFinite with index, or ctx.Err(); Determinism: ascending bar order.
// AI-Hints: validate even rows that will be masked by either warmup period.
// Complexity: Time O(n), Space O(1); cancellation polled every 1024 entries.
func validateFinite(ctx context.Context, high, low, closePrices []float64) error {
	for i, closePrice := range closePrices {
		if i&pollMask == 0 {
			if err := ctx.Err(); err != nil {
				return err // Abort before examining this block of observations.
			}
		}
		if !finite(closePrice) || !finite(high[i]) || !finite(low[i]) {
			return fmt.Errorf(barErrorFormat, i, ErrNonFinite) // Keep the first failing index.
		}
	}
	return nil // Geometry may now use ordinary ordered finite comparisons.
}

// validateGeometry enforces low <= close <= high for every admitted finite row.
// It deliberately runs after the whole-history finite pass and permits negative prices.
//
// Implementation:
//   - Stage 1: Poll context at fixed block boundaries, checking ordered geometry.
//   - Stage 2: Reject the first invalid bar or confirm context before admission completes.
//
// Inputs: finite aligned read-only candles; Returns: nil only after the final context check.
// Errors: ErrBar with index, or ctx.Err(); Determinism: ascending index order.
// AI-Hints: no epsilon or clamping is allowed; negative finite prices are legitimate.
// Complexity: Time O(n), Space O(1); the polling cadence matches validateFinite.
func validateGeometry(ctx context.Context, high, low, closePrices []float64) error {
	for i, closePrice := range closePrices {
		if i&pollMask == 0 {
			if err := ctx.Err(); err != nil {
				return err // Do not inspect a new block after cancellation is observed.
			}
		}
		if low[i] > closePrice || closePrice > high[i] {
			return fmt.Errorf(barErrorFormat, i, ErrBar) // Also rejects every inverted range.
		}
	}
	return ctx.Err() // Final admission check, including zero-length histories.
}

// validate establishes the full public admission policy without retaining data.
// Each stage is intentionally ordered: context, options, shape, capacity, finite
// prices, then candle geometry. No result or dependency is allocated here.
//
// Implementation:
//   - Stage 1: Admit the context and immutable scalar policy.
//   - Stage 2: Establish aligned lengths and bound aggregate slice payload arithmetic.
//   - Stage 3: Scan all prices for finiteness, then all candles for geometry.
//
// Complexity:
//   - Time O(n), Space O(1) on successful admission; early failures may be O(1).
//
// AI-Hints:
//   - Do not merge the data passes: that changes error precedence across indexes.
//   - The size bound is arithmetic admission, not a guarantee of available RAM.
func validate(ctx context.Context, high, low, closePrices []float64, opts Options) error {
	if ctx == nil {
		return ErrNilContext // An absent context wins over every other admission error.
	}
	if err := ctx.Err(); err != nil {
		return err // No option or input inspection on pre-cancellation.
	}
	if err := validateOptions(opts); err != nil {
		return err // Even empty inputs require a usable policy.
	}
	if err := validateShape(high, low, closePrices); err != nil {
		return err // Establish safe aligned indexing before reading any prices.
	}
	if len(closePrices) > math.MaxInt/payloadBytes {
		return ErrOverflow // Division-based admission avoids overflowing an n*payload product.
	}
	if err := validateFinite(ctx, high, low, closePrices); err != nil {
		return err // Every non-finite price has priority over finite geometry errors.
	}
	return validateGeometry(ctx, high, low, closePrices)
}
