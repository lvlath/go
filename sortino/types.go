// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino defines explicit scaling policy and the detached summary artifact.
// This file fixes field invariants, machine-readable reasons and nil-receiver semantics.
package sortino

const (
	// ReasonInsufficient identifies a successfully admitted batch of length zero.
	// Both validity flags are false, both payloads are +0 and Count is zero.
	// Check this code only after a nil error; it is not a failed input validation.
	ReasonInsufficient = "insufficient"
	// ReasonZeroDownside identifies a nonempty batch without any exact negative excess.
	// Both validity flags are false, both payloads are +0 and Count is the full length.
	// This code reports an undefined ratio, not evidence of a risk-free investment.
	ReasonZeroDownside = "zero_downside"
	// AnnualizationIIDScaling names the conditional square-root-of-K convention.
	// Record it with K in reports; it is not evidence of independent returns.
	// This immutable metadata code is not an option or a claim of corrected long-run risk.
	AnnualizationIIDScaling = "iid_scaling_assumed"
)

// Options selects the explicit annualization policy for the Sortino ratio.
// The zero value requests only the per-period coefficient; the downside definition never changes.
//
// Implementation:
//   - Stage 1: validate K before inspecting shape or observations.
//   - Stage 2: compute the canonical full-count downside ratio.
//   - Stage 3: for K > 0 and a defined ratio, round the annualized result independently.
//
// Behavior highlights:
//   - No calendar inference, DDOF, or implicit target.
//
// Inputs:
//   - PeriodsPerYear: finite nonnegative frequency K, including fractional values.
//
// Returns:
//   - A value-copy policy with no shared references.
//
// Errors:
//   - Compute returns ErrInvalidOption for negative or nonfinite K.
//
// Determinism:
//   - Identical K selects identical scaling; either signed zero disables it.
//
// Complexity:
//   - Time O(1), Space O(1) for policy validation.
//
// Notes:
//   - The caller establishes sampling frequency and target units.
//
// AI-Hints:
//   - Do not introduce DDOF or silently assume 252 trading days.
type Options struct {
	// PeriodsPerYear is the caller-selected number of equal observation periods
	// per reporting year, used only as K in sqrt(K). Both signed zeros disable
	// scaling; positive fractional values are admitted. Negative or nonfinite
	// values fail with ErrInvalidOption before inspecting input shape.
	PeriodsPerYear float64
}

// Result is the owning summary of one admitted batch of aligned observations.
// It distinguishes a defined zero score from the two successful undefined states.
//
// Implementation:
//   - Stage 1: set Count from the full validated length.
//   - Stage 2: classify insufficient or zero downside, or round the exact ratio.
//   - Stage 3: independently round requested annualization and publish atomically.
//
// Behavior highlights:
//   - Valid iff the batch contains a strictly negative exact excess.
//   - Reason is empty iff Valid; AnnualizedValid implies Valid.
//   - Every zero payload is positive zero, including rounded-to-zero values.
//
// Inputs:
//   - Construct through Compute; a manually built Result is not evidence of admission.
//
// Returns:
//   - All fields are detached scalars or immutable strings; a value copy suffices.
//
// Errors:
//   - Compute returns nil Result on every error, even if only annualization fails.
//
// Determinism:
//   - Exact accumulation makes numeric outputs bit-invariant under paired permutations.
//
// Complexity:
//   - Space O(1) for the complete summary.
//
// Notes:
//   - Caller mutation is allowed; synchronize writes to shared results.
//
// Nilability:
//   - IsNil reports pointer presence, not analytical validity.
//
// AI-Hints:
//   - Never rank an undefined score as measured zero or infinity.
//   - Preserve K and the annualization convention alongside reports.
type Result struct {
	// Value is the independently rounded per-period Sortino, or +0 when undefined.
	// A defined zero is a real measurement and must be distinguished by Valid.
	Value float64
	// Annualized is the independently rounded exact ratio times sqrt(K).
	// It is +0 when AnnualizedValid is false, not a substitute for the base score.
	Annualized float64
	// Valid indicates that the admitted batch has at least one strictly negative exact excess.
	// It does not indicate statistical reliability, economic suitability or positive performance.
	Valid bool
	// AnnualizedValid is true exactly when Valid is true and the admitted K is positive.
	// Either required output overflowing prevents publication of the entire Result.
	AnnualizedValid bool
	// Reason is empty on defined success, otherwise ReasonInsufficient or ReasonZeroDownside.
	// It is a stable machine code, not an error string.
	Reason string
	// Count is the full number of admitted pairs, including zero and positive excess.
	// It is neither the number of shortfalls nor the number of calendar days.
	Count int
}

// IsNil reports whether the receiver is a nil pointer without dereferencing it.
// It implements the structural core.Nilable convention without importing core.
//
// Implementation:
//   - Stage 1: compare the receiver pointer to nil without reading any fields.
//   - Stage 2: return the boolean comparison unchanged.
//
// Behavior highlights:
//   - A typed nil stored in an interface is detected safely.
//
// Returns:
//   - True exactly when the receiver is nil, regardless of analytical status.
//
// Errors:
//   - None; nil receivers are supported.
//
// Determinism:
//   - Pure pointer comparison; no mutation or allocation.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Non-nil does not imply Valid; the manually constructed zero value is not a computed report.
//
// AI-Hints:
//   - Do not replace the nil check with reflection or check Valid instead.
func (r *Result) IsNil() bool {
	return r == nil // Do not dereference a receiver that may be typed nil.
}
