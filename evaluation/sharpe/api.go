// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe defines the canonical batch facade and explicit estimator shortcuts.
// This file assembles policies and publishes only complete numerical results.
package sharpe

import "context"

// Compute calculates the mean exact excess return divided by its standard deviation.
// It optionally publishes an independently rounded IID-scaled annualized ratio.
//
// Implementation:
//   - Stage 1: validate context, options and equal input lengths before reading data.
//   - Stage 2: scan finite pairs in ascending index order and accumulate exact centered moments.
//   - Stage 3: classify undefined states, round requested outputs and check cancellation before publication.
//
// Behavior highlights:
//   - Options{} selects population variance and disables annualization.
//   - The first exact excess is the centering anchor; no floating excess, mean or SD is materialized.
//   - An exactly constant excess series and fewer than two observations are successful undefined states.
//   - Annualization uses the unrounded mathematical ratio; a valid zero remains valid.
//
// Inputs:
//   - ctx: non-nil active context; cancellation is polled at most 1024 observations apart and before publication.
//   - returns: finite simple returns as per-period fractions, read-only during the call.
//   - riskFreePerPeriod: finite fractions for the same periods, in the same order and length; no implicit zero rate.
//   - opts: value-copy estimator and sampling policy, DDOF in {0,1}, finite K >= 0.
//
// Returns:
//   - *Result: detached summary with Count equal to input length, independent validity flags and machine reason.
//   - error: nil on a defined or undefined successful calculation; any error returns nil Result.
//
// Errors:
//   - ErrNilContext: absent context interface; ctx.Err(): cancellation or deadline expiry.
//   - ErrInvalidOption: invalid denominator correction or annualization factor.
//   - ErrShape: unequal lengths, including a missing nonempty counterpart.
//   - ErrNonFinite: NaN or infinity in either input, even for insufficient data.
//   - ErrOverflow: exact magnitude of a required output exceeds math.MaxFloat64.
//
// Determinism:
//   - Validation scans index order, returns before risk-free within each pair; exact moments are permutation invariant.
//   - Final rounding is nearest-even; exact zero and rounded-to-zero values are canonical +0.
//
// Complexity:
//   - Time O(n) bounded-width arithmetic operations, Space O(1) on a fixed machine architecture.
//   - Big-integer multiplication and square root have operand-width-dependent cost; no O(n) excess allocation.
//
// Notes:
//   - Independent calls are safe concurrently; concurrent mutation of input slices is unsupported.
//   - No references to inputs or mutable global state are retained. Nil and empty slices are equivalent at length zero.
//   - Annualization is a caller-selected convention, not a serial-dependence adjustment or a performance guarantee.
//
// AI-Hints:
//   - Never pre-subtract risk-free in float64 or annualize the already rounded Value.
//   - Inspect err, then Valid and AnnualizedValid; undefined is not a measured zero or an infinite score.
//   - Supply rate conversions, matched intervals and evaluation metadata outside the kernel.
func Compute(ctx context.Context, returns, riskFreePerPeriod []float64, opts Options) (*Result, error) {
	// Reject invalid policy and shape before indexing either caller-owned slice.
	if err := validate(ctx, returns, riskFreePerPeriod, opts); err != nil {
		return nil, err
	}
	// Delegate all numerical work and undefined-state selection to one kernel.
	result, err := compute(ctx, returns, riskFreePerPeriod, opts)
	if err != nil {
		return nil, err // No partially usable result escapes a failed calculation.
	}
	// Cover finalization and short/empty input paths, which may not poll again in the scan.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil // Publish only after the final cancellation boundary.
}

// ComputeDefault computes the population-denominator per-period Sharpe ratio.
// It is the exact zero-Options shortcut, not a separate estimator.
//
// Implementation:
//   - Stage 1: construct Options{}.
//   - Stage 2: delegate validation and exact arithmetic to Compute.
//   - Stage 3: return the complete canonical result and error unchanged.
//
// Behavior highlights:
//   - Both insufficient and zero-variance statuses are preserved; no diagnostics are discarded.
//
// Inputs:
//   - ctx: active non-nil context.
//   - returns, riskFreePerPeriod: equal-length, finite, aligned per-period fractions.
//
// Returns:
//   - *Result: owning summary, or nil on any error.
//   - error: the same identity and precedence as the equivalent Compute call.
//
// Errors:
//   - Exactly the context and sentinel categories documented by Compute.
//
// Determinism:
//   - Identical input traversal, classification and rounding to the matching Compute call.
//
// Complexity:
//   - Time O(n) bounded-width operations, Space O(1) for fixed binary64/machine-int widths.
//
// Notes:
//   - The zero policy disables annualization; use ComputeSample for a sample denominator.
//
// AI-Hints:
//   - Do not substitute a nil risk-free series or infer a calendar from this shortcut.
func ComputeDefault(ctx context.Context, returns, riskFreePerPeriod []float64) (*Result, error) {
	return Compute(ctx, returns, riskFreePerPeriod, Options{}) // Preserve canonical validation and publication.
}

// ComputePopulation computes Sharpe with a population standard deviation.
// It selects divisor n and lets the caller explicitly enable annualization.
//
// Implementation:
//   - Stage 1: construct the named DDOF and caller-provided K policy.
//   - Stage 2: delegate validation and exact arithmetic to Compute.
//   - Stage 3: return the complete canonical result and error unchanged.
//
// Behavior highlights:
//   - Both insufficient and zero-variance statuses are preserved; no diagnostics are discarded.
//
// Inputs:
//   - ctx: active non-nil context.
//   - returns, riskFreePerPeriod: equal-length, finite, aligned per-period fractions.
//   - periodsPerYear: finite K >= 0; zero disables IID annualization.
//
// Returns:
//   - *Result: owning summary, or nil on any error.
//   - error: the same identity and precedence as the equivalent Compute call.
//
// Errors:
//   - Exactly the context and sentinel categories documented by Compute.
//
// Determinism:
//   - Identical input traversal, classification and rounding to the matching Compute call.
//
// Complexity:
//   - Time O(n) bounded-width operations, Space O(1) for fixed binary64/machine-int widths.
//
// Notes:
//   - Pass K=0 for a per-period report or a positive finite K for IID scaling.
//
// AI-Hints:
//   - Do not substitute a nil risk-free series or infer a calendar from this shortcut.
func ComputePopulation(ctx context.Context, returns, riskFreePerPeriod []float64, periodsPerYear float64) (*Result, error) {
	return Compute(ctx, returns, riskFreePerPeriod, Options{DDOF: DDOFPopulation, PeriodsPerYear: periodsPerYear}) // Preserve canonical validation and publication.
}

// ComputeSample computes Sharpe with a sample standard deviation (Bessel correction).
// It selects divisor n-1 while preserving all canonical result and error semantics.
//
// Implementation:
//   - Stage 1: construct the named DDOF and caller-provided K policy.
//   - Stage 2: delegate validation and exact arithmetic to Compute.
//   - Stage 3: return the complete canonical result and error unchanged.
//
// Behavior highlights:
//   - Both insufficient and zero-variance statuses are preserved; no diagnostics are discarded.
//
// Inputs:
//   - ctx: active non-nil context.
//   - returns, riskFreePerPeriod: equal-length, finite, aligned per-period fractions.
//   - periodsPerYear: finite K >= 0; zero disables IID annualization.
//
// Returns:
//   - *Result: owning summary, or nil on any error.
//   - error: the same identity and precedence as the equivalent Compute call.
//
// Errors:
//   - Exactly the context and sentinel categories documented by Compute.
//
// Determinism:
//   - Identical input traversal, classification and rounding to the matching Compute call.
//
// Complexity:
//   - Time O(n) bounded-width operations, Space O(1) for fixed binary64/machine-int widths.
//
// Notes:
//   - A sample denominator does not imply an unbiased Sharpe estimator or statistical inference.
//
// AI-Hints:
//   - Do not substitute a nil risk-free series or infer a calendar from this shortcut.
func ComputeSample(ctx context.Context, returns, riskFreePerPeriod []float64, periodsPerYear float64) (*Result, error) {
	return Compute(ctx, returns, riskFreePerPeriod, Options{DDOF: DDOFSample, PeriodsPerYear: periodsPerYear}) // Preserve canonical validation and publication.
}
