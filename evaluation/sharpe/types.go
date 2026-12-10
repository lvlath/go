// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe defines the explicit estimator policy and detached evaluation artifact.
// These types keep arithmetic, analytical availability and caller metadata separate.
package sharpe

// DDOFPopulation selects the population denominator n.
// It is also the zero-value Options policy; at least two periods are still required.
const DDOFPopulation = 0

// DDOFSample selects the sample denominator n-1 (Bessel correction).
// It does not assert that the ratio itself is an unbiased estimator.
const DDOFSample = 1

// ReasonInsufficient identifies an admitted series with fewer than two periods.
// Both numeric fields are +0 and both validity flags are false, with no error.
const ReasonInsufficient = "insufficient"

// ReasonZeroVariance identifies exactly constant excess returns for n >= 2.
// The ratio is undefined even when the common excess is positive or negative.
const ReasonZeroVariance = "zero_variance"

// AnnualizationIIDScaling names the conditional square-root-of-K convention.
// Persist this code with Options when K > 0; it is not evidence that returns are IID.
const AnnualizationIIDScaling = "iid_scaling_assumed"

// Options selects the variance denominator and optional annualization convention.
// Its zero value uses population variance and requests only the per-period ratio.
//
// Implementation:
//   - Stage 1: validate DDOF and K before examining shape or observations.
//   - Stage 2: use n-DDOF in the exact squared ratio.
//   - Stage 3: if defined and K > 0, independently round the scaled ratio.
//
// Behavior highlights:
//   - No implicit annual frequency or automatic estimator selection.
//
// Inputs:
//   - DDOF: exactly DDOFPopulation or DDOFSample.
//   - PeriodsPerYear: finite nonnegative frequency, including fractional positive values.
//
// Returns:
//   - Passed by value; no shared references or mutable policy state.
//
// Errors:
//   - Compute returns ErrInvalidOption for unsupported DDOF, negative or nonfinite K.
//
// Determinism:
//   - The same options always select the same divisor and scaling rule.
//
// Complexity:
//   - Time O(1) policy validation, Space O(1).
//
// Notes:
//   - Negative zero K is equivalent to zero and disables annualization.
//   - The caller establishes frequency, rate conversions and interval comparability.
//
// AI-Hints:
//   - Do not mistake DDOF=1 for an IID test or hard-code a trading calendar.
type Options struct {
	// DDOF is the degrees-of-freedom correction to the variance divisor n-DDOF.
	DDOF int
	// PeriodsPerYear is K in sqrt(K); zero disables annualization, not the base ratio.
	PeriodsPerYear float64
}

// Result is a detached, caller-owned Sharpe summary for one matched batch.
// It distinguishes analytical undefined states from errors and from a valid zero.
//
// Implementation:
//   - Stage 1: set Count after all input pairs have passed validation.
//   - Stage 2: select undefined reason or publish a finite per-period ratio.
//   - Stage 3: publish annualization only if requested and defined, after cancellation checks.
//
// Behavior highlights:
//   - Invalid numeric payloads are canonical +0; Reason is empty exactly when Valid is true.
//   - AnnualizedValid implies Valid, but Valid alone does not imply annualization was requested.
//
// Returns:
//   - Compute returns an independent pointer on success; every error returns nil.
//
// Errors:
//   - Undefined states have no error. IsNil itself never returns an error.
//
// Determinism:
//   - Count, flags and exact nearest-even values depend only on admitted pairs and Options.
//
// Complexity:
//   - Storage O(1); a value copy detaches all fields (strings are immutable).
//
// Notes:
//   - Caller may mutate the artifact after return; synchronize such mutation if shared.
//   - A manually constructed zero Result is not evidence that a calculation ran.
//
// Nilability:
//   - IsNil safely handles a nil pointer, including a typed nil in an interface.
//
// AI-Hints:
//   - Never rank an undefined score as numeric zero. Preserve the reason and both flags.
//   - Keep the actual Options and AnnualizationIIDScaling alongside the result in reports.
type Result struct {
	// Value is the independently rounded per-period Sharpe; +0 when undefined.
	Value float64
	// Annualized is the independently rounded exact ratio times sqrt(K); +0 when unavailable.
	Annualized float64
	// Valid indicates that at least two observations have positive exact variance.
	Valid bool
	// AnnualizedValid indicates Valid and an explicitly requested positive K.
	AnnualizedValid bool
	// Reason is empty on defined results, otherwise ReasonInsufficient or ReasonZeroVariance.
	Reason string
	// Count is the admitted number of paired periods on successful return.
	Count int
}

// IsNil reports whether the Result receiver is a nil pointer.
// It structurally implements core.Nilable without importing the graph package.
//
// Implementation:
//   - Stage 1: compare the receiver pointer to nil without dereferencing it.
//   - Stage 2: return the comparison unchanged.
//
// Behavior highlights:
//   - Safe even when an interface contains a typed-nil *Result.
//
// Returns:
//   - bool: true exactly for a nil pointer, regardless of analytical validity.
//
// Errors:
//   - None; no allocation or state mutation.
//
// Determinism:
//   - Pure pointer comparison.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Non-nil does not mean Valid or AnnualizedValid.
//
// AI-Hints:
//   - Use IsNil for pointer presence, not reflection or analytical-state detection.
func (r *Result) IsNil() bool {
	return r == nil // A typed nil is detected without touching any field.
}
