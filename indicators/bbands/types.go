// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands defines explicit window policy and detached aligned result carriers.
// This file owns field invariants and nilability independently of the numerical kernel.
package bbands

// Options defines the explicit arithmetic-window and dispersion policy.
// No defaults or implicit changes of estimator are applied by Compute.
//
// Implementation:
//   - Stage 1: Compute checks period, DDOF and multiplier before scanning history.
//   - Stage 2: The kernel uses the same policy for every current-inclusive window.
//
// Behavior highlights:
//   - DDOF changes only the variance denominator; the arithmetic mean still divides by P.
//   - Multiplier controls half-width, not the underlying estimator or observation count.
//   - A zero-valued Options is invalid; ComputeClassic is a separate explicit preset.
//
// Inputs:
//   - Period >= 1, DDOF in {0,1}, Period > DDOF, finite Multiplier > 0.
//
// Returns:
//   - Value configuration; Compute receives a copy and retains no references.
//
// Errors:
//   - Invalid configurations produce ErrInvalidOption in Compute before history access.
//
// Determinism:
//   - Identical options select identical window mathematics and mask semantics.
//
// Complexity:
//   - Time O(1) to validate, Space O(1) to store.
//
// Notes:
//   - Period counts observations, not elapsed time; a window may be longer than the history.
//
// AI-Hints:
//   - DDOF=0 is population variance, not an omitted option.
//   - Do not replace SMA with EMA or infer k from a zero-valued field.
type Options struct {
	// Period is the number of consecutive observations, including the current one.
	// The first Period-1 positions have no complete window.
	Period int

	// DDOF is the variance denominator correction: 0 for population, 1 for sample.
	// The denominator Period-DDOF must remain strictly positive.
	DDOF int

	// Multiplier is the strictly positive finite standard-deviation multiplier k.
	// Its exact represented binary64 value is used before final channel rounding.
	Multiplier float64
}

// Result owns five aligned numerical channels and three independent masks.
// A false mask means its associated payload is positive zero, not a measurement.
//
// Implementation:
//   - Stage 1: Allocate detached slices of the full input length, initially masked.
//   - Stage 2: Populate defined channels from exact centered moments in index order.
//   - Stage 3: Publish the result only after every window and final context check succeeds.
//
// Behavior highlights:
//   - The bands share Valid; derivatives have separate masks.
//   - PercentB may be outside [0,1]; Bandwidth is a dimensionless ratio.
//   - Equal displayed bands may coexist with strictly positive exact dispersion.
//   - A defined nonzero result may round to signed zero without changing its mask.
//
// Inputs:
//   - Constructed by Compute or its explicit convenience facades.
//
// Returns:
//   - Every slice has input length; empty successful results have non-nil empty slices.
//
// Errors:
//   - Compute and its wrappers return a nil *Result on every error, never a partial artifact.
//
// Determinism:
//   - Index i describes exactly the window ending at observation i.
//
// Complexity:
//   - Space O(n), 43*n bytes of slice payload with eight-byte float64 and one-byte bool,
//     excluding slice headers, allocation rounding and temporary numerical workspace.
//
// Notes:
//   - Callers own and may mutate all returned slices; no package-side retention or cross-channel aliasing.
//   - Concurrent mutation/read of the same slice requires caller synchronization.
//
// Nilability:
//   - IsNil is safe on a nil receiver; field access requires a non-nil receiver.
//
// AI-Hints:
//   - Never infer dispersion from Upper-Lower or use Valid as the derivative readiness mask.
//   - Check the relevant mask even when the numeric payload is zero.
type Result struct {
	// Middle is the arithmetic mean in input units, rounded independently to binary64.
	Middle []float64
	// Upper is the exact mean plus k*standard deviation, rounded once for display.
	Upper []float64
	// Lower is the exact mean minus k*standard deviation, rounded once for display.
	Lower []float64

	// PercentB is the dimensionless unclamped position 1/2+(x-mean)/(2*k*sigma).
	// Values below zero or above one indicate an excursion beyond the exact bands.
	PercentB []float64
	// Bandwidth is the dimensionless 2*k*sigma/mean, defined only for positive exact mean.
	// A constant positive window yields a valid zero; this is not a percentage.
	Bandwidth []float64

	// Valid marks full-window readiness of Middle, Upper and Lower together.
	Valid []bool
	// PercentBValid marks full windows with strictly positive exact dispersion.
	PercentBValid []bool
	// BandwidthValid marks full windows with strictly positive exact mean.
	BandwidthValid []bool
}

// IsNil reports whether the result pointer itself is nil.
// It implements the core.Nilable method contract without introducing a graph dependency.
//
// Implementation:
//   - Stage 1: Compare the receiver pointer with nil without dereferencing it.
//   - Stage 2: Return the boolean directly, without allocation or mutation.
//
// Behavior highlights:
//   - Safe for a typed nil pointer stored in an interface.
//   - A non-nil zero-value or empty successful Result is not nil.
//
// Inputs:
//   - r: any receiver, including a typed nil pointer.
//
// Returns:
//   - bool: true exactly when the receiver is nil.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pointer nilness only; no field or external state is read.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This method does not validate caller-mutated fields or indicate window readiness.
//
// AI-Hints:
//   - Do not infer nilness from len(Middle), zero payloads or readiness masks.
func (r *Result) IsNil() bool {
	return r == nil // Inspect only pointer identity, never a field of a possibly nil receiver.
}
