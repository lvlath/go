// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor defines the detached closed-trade report and status protocol.
// This file separates analytical validity from result pointer presence.
package profitfactor

const (
	// ReasonNoTrades identifies an admitted batch containing no closed trades.
	// All counts and sums are zero, Valid is false and Value is positive zero.
	// Use it to distinguish a missing completed-cycle sample from a loss-free sample;
	// it is a successful status, not an error or a ranking score.
	ReasonNoTrades = "no_trades"

	// ReasonNoLosses identifies a nonempty batch with no negative trade PnL.
	// Valid is false and Value is positive zero, even when all trades are flat.
	// Exact sums and counts remain available; a positive profit cannot define P/0.
	ReasonNoLosses = "no_losses"
)

// Result is the owning summary of a successfully admitted closed-trade batch.
// It carries both exact monetary aggregates and the separately rounded ratio.
//
// What / Why:
//   - Distinguishes an undefined ratio from a measured zero and preserves audit sums.
//
// Implementation:
//   - Stage 1: classify every trade and accumulate exact nonnegative integers.
//   - Stage 2: publish canonical decimal sums and classify denominator availability.
//   - Stage 3: round a defined exact ratio once and check context before publication.
//
// Behavior highlights:
//   - Wins+Losses+Flat equals the input length; Valid iff Losses > 0.
//   - Reason is empty iff Valid; all zero payloads are positive zero.
//   - Monetary strings are canonical unsigned base-10 integers, including "0".
//
// Inputs:
//   - Obtain from Compute; a manually constructed Result is not an admitted report.
//
// Returns:
//   - Detached scalars and immutable strings. No input or mutable big.Int aliases.
//
// Errors:
//   - Compute returns a nil *Result on every error, never a partial summary.
//
// Determinism:
//   - Every field, including Value's binary64 bits, is invariant under permutation.
//
// Complexity:
//   - O(1) storage on fixed Go architectures; O(64+log n) bits in the variable-width model.
//
// Notes:
//   - A value copy is sufficient; synchronize caller-side concurrent writes.
//   - The zero value of Result is not a published report (its sum strings are empty).
//   - The ratio is dimensionless; the strings retain the caller-selected monetary unit.
//   - Preserve exact strings when serializing audit data; Value is not a monetary amount.
//
// Nilability:
//   - IsNil distinguishes pointer absence from analytical validity.
//
// AI-Hints:
//   - Never rank an undefined ratio as a measured zero or infinite performance.
//   - Preserve the monetary strings rather than reconstructing them from Value.
type Result struct {
	// Value is the nearest-even binary64 ratio, or +0 when undefined.
	// A defined zero means no winning PnL with positive gross loss.
	Value float64
	// Valid reports whether the denominator is strictly positive.
	// It does not certify sample size, strategy quality, or data completeness.
	Valid bool
	// Reason is empty when Valid, otherwise ReasonNoTrades or ReasonNoLosses.
	// Treat these stable codes as protocol values, independent of error messages.
	Reason string
	// GrossProfitUnits is the exact sum of positive net PnL in input units.
	// Canonical decimal digits, including "0"; not profit before fees.
	GrossProfitUnits string
	// GrossLossUnits is the exact magnitude of all negative net PnL in input units.
	// Nonnegative decimal digits, not the signed loss and not an int64-limited amount.
	GrossLossUnits string
	// Wins counts strictly positive net PnL observations.
	// A gross winner that becomes a net loss after costs belongs to Losses.
	Wins int
	// Losses counts strictly negative net PnL observations.
	// Each completed cycle contributes once, independently of loss magnitude.
	Losses int
	// Flat counts exactly zero net PnL observations.
	// Flats remain in the trade count but contribute to neither monetary sum.
	Flat int
}

// IsNil reports whether r is a nil pointer.
// It satisfies the core.Nilable method contract without importing core or inspecting validity.
// Implementation:
//   - Stage 1: compare the receiver directly to nil; do not dereference it.
//
// Behavior highlights:
//   - A typed-nil *Result held behind an interface reports true.
//
// Inputs:
//   - r: any receiver, including nil and a non-nil zero-value Result.
//
// Returns:
//   - bool: true for a nil receiver; false for every non-nil receiver.
//
// Errors:
//   - None; nil receiver is an ordinary supported state.
//
// Determinism:
//   - Depends only on receiver presence, never on fields or shared state.
//
// Complexity:
//   - Time O(1), Space O(1); no allocations or mutations.
//
// Notes:
//   - IsNil does not validate a caller-constructed Result or its analytical fields.
//
// AI-Hints:
//   - IsNil and Valid answer different questions, including on an empty batch.
//   - Do not replace this pointer check with reflection or a field-based predicate.
func (r *Result) IsNil() bool {
	return r == nil // Safe even when an interface holds a typed-nil receiver.
}
