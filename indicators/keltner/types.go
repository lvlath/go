// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner defines explicit composition policy and detached result carriers.
// This file owns public field invariants, ownership and nilability.
package keltner

import "github.com/lvlath/go/indicators/ema"

// Options selects independent trend and volatility horizons, width and initialization.
// The policy is copied by value and never infers missing parameters from the data.
//
// Implementation:
//   - Stage 1: Compute validates both periods, the multiplier and the seed enum.
//   - Stage 2: Forward periods and seed to the respective public batch APIs.
//   - Stage 3: Apply the multiplier only to the published ATR during band assembly.
//
// Behavior highlights:
//   - Options{} is invalid; ComputeClassic selects a separate explicit preset.
//   - Periods greater than history length are valid, not allocation requests.
//
// Inputs:
//   - MeanPeriod in [1, MaxInt-1], ATRPeriod in [1, MaxInt].
//   - Multiplier finite and strictly positive; Seed is ema.SeedSMA or ema.SeedFirst.
//
// Returns:
//   - Scalar policy; Compute retains no reference to the caller's configuration.
//
// Errors:
//   - ErrInvalidOption on unsupported policy, before input inspection.
//
// Determinism:
//   - Equal configurations select the same dependency recurrences and band rounding.
//
// Complexity:
//   - Time O(1), Space O(1) for policy validation and storage.
//
// Notes:
//   - Periods count observations, not calendar days; MeanPeriod+1 must fit int.
//   - Multiplier is dimensionless and controls half-width, not total width.
//
// AI-Hints:
//   - SeedFirst changes only EMA initialization, never ATR readiness.
//   - Match both periods and seed before comparing another indicator implementation.
type Options struct {
	// MeanPeriod is the EMA observation count in [1, MaxInt-1].
	// With SeedSMA its first possible measurement is at MeanPeriod-1.
	MeanPeriod int
	// ATRPeriod is the independent Wilder smoothing count in [1, MaxInt].
	// Its first possible measurement is at ATRPeriod-1, regardless of Seed.
	ATRPeriod int
	// Multiplier is the exact represented positive finite ATR half-width scale.
	// It never changes the underlying EMA, ATR or their readiness masks.
	Multiplier float64
	// Seed selects exact SMA initialization or the first-close EMA initialization.
	// The zero enum is ema.SeedSMA, not a default for the remaining options.
	Seed ema.Seed
}

// Result owns three aligned price channels and their shared readiness mask.
// Every valid row uses the published EMA and ATR; unavailable rows contain +0.
//
// Implementation:
//   - Stage 1: Allocate four independent slices of the original history length.
//   - Stage 2: Populate only jointly ready rows with finite nearest-even bands.
//   - Stage 3: Transfer ownership after the final cancellation check succeeds.
//
// Behavior highlights:
//   - All channels have the same length; all empty successful slices are non-nil.
//   - Valid zero and equal displayed bands are possible and not missing values.
//   - Valid band underflow may preserve a negative zero; masked rows are always +0.
//   - For valid rows Lower <= Middle <= Upper; negative prices are permitted.
//
// Inputs:
//   - Produced by Compute or its explicit convenience facades from admitted candles.
//
// Returns:
//   - Detached caller-owned slices; no dependency backing array is retained.
//
// Errors:
//   - Every batch error returns nil rather than a partially populated Result.
//
// Determinism:
//   - Index i describes the original observation i and its current-inclusive prefix.
//
// Complexity:
//   - Space O(n) (25*n bytes of slice payload); indexed access is O(1).
//
// Notes:
//   - Copying the struct copies slice headers, not backing arrays.
//   - Callers may mutate their results; concurrent readers and writers need synchronization.
//
// Nilability:
//   - IsNil is safe on nil receivers; field access requires a non-nil receiver.
//
// AI-Hints:
//   - Check Valid, never infer readiness from a zero price or collapsed band.
//   - Current-inclusive bands are not a threshold known before that bar closes.
type Result struct {
	// Middle is the published EMA in price units at jointly ready indexes.
	Middle []float64
	// Upper is RN64(Middle + Multiplier*ATR), without an intermediate width rounding.
	Upper []float64
	// Lower is RN64(Middle - Multiplier*ATR), independently rounded from Upper.
	Lower []float64
	// Valid is the intersection of EMA and ATR readiness; false masks all three bands.
	Valid []bool
}

// IsNil reports pointer absence, independently of shape or readiness.
// It implements the core.Nilable method contract without importing graph infrastructure.
//
// Implementation:
//   - Stage 1: Compare the receiver pointer with nil without reading any fields.
//   - Stage 2: Return the comparison directly, without allocation or mutation.
//
// Behavior highlights:
//   - Safe on a typed nil pointer stored behind an interface.
//   - Empty and all-warmup allocated results are non-nil.
//
// Inputs:
//   - r: any *Result receiver, including a typed nil pointer.
//
// Returns:
//   - bool: true exactly when r == nil.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pure pointer identity; no fields, data or package state are read.
//
// Complexity:
//   - Time O(1), Space O(1), no allocations.
//
// Notes:
//   - This method is not a shape validator or readiness predicate.
//
// AI-Hints:
//   - Use Nilable-aware interface checks rather than reflection or slice length.
func (r *Result) IsNil() bool {
	return r == nil // Pointer presence only; never dereference the receiver.
}
