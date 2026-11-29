// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino exposes the canonical batch facade and explicit policy shortcuts.
// This file admits caller data and publishes only complete results; arithmetic stays in the kernel.
package sortino

import "context"

// Compute measures mean exact excess return divided by downside RMS over all n.
// It optionally returns a separately rounded square-root-of-K annualized coefficient.
//
// Implementation:
//   - Stage 1: validate context, options and shape before reading observations.
//   - Stage 2: validate finite pairs and accumulate exact dyadic moments in one pass.
//   - Stage 3: classify undefined states, round requested outputs and poll before publication.
//
// Behavior highlights:
//   - All n observations normalize both moments; only negative excess contributes squared downside.
//   - A negative single observation or negative constant yields exactly -1.
//   - Empty or no-negative-excess samples produce explicit undefined states, not infinity.
//   - Annualization never uses the already rounded Value.
//
// Inputs:
//   - ctx: non-nil active context; polled at index zero, every 1024 pairs and before publication.
//   - returns: read-only finite simple period returns, as fractions (0.01 = 1%).
//   - targetPerPeriod: read-only finite MAR fractions for the same periods and length.
//   - opts: finite nonnegative K; zero disables scaling. No default calendar.
//
// Returns:
//   - *Result: detached scalar summary, including Count, flags and Reason.
//   - error: nil on defined or undefined success; every error returns nil Result.
//
// Errors:
//   - ErrNilContext or ctx.Err(): absent context or cancellation/deadline.
//   - ErrInvalidOption: invalid K, before input shape.
//   - ErrShape: different lengths; also ErrNilInput if one counterpart is nil.
//   - ErrNonFinite: NaN/Inf in either input, before analytical classification.
//   - ErrOverflow: an exact requested coefficient magnitude exceeds math.MaxFloat64.
//
// Determinism:
//   - Ascending index validation, return before target; exact sums are paired-permutation invariant.
//   - Each output is rounded nearest-even; zeros are canonical +0.
//
// Complexity:
//   - Time O(n) bounded-width arithmetic operations; extra space O(1) on fixed binary64/int widths.
//   - Integer operation cost depends on operand width; no excess history or retained inputs.
//
// Notes:
//   - Nil and empty are equivalent at length zero; never infer a missing target.
//   - Independent calls may run concurrently on stable data; concurrent input mutation is unsupported.
//   - Cancellation concurrent with another error after admission follows first observed failure.
//   - Scaling assumes a caller-selected convention, not an IID test or guarantee of profit.
//
// AI-Hints:
//   - Never divide by the negative count or n-1; do not center downside about a mean.
//   - Never pre-subtract target in float64 or annualize the rounded Value.
//   - Check err before flags and flags before ranking numerical payloads.
func Compute(ctx context.Context, returns, targetPerPeriod []float64, opts Options) (*Result, error) {
	// Stage 1: reject context, policy and shape failures before indexing caller data.
	if err := validate(ctx, returns, targetPerPeriod, opts); err != nil {
		return nil, err
	}
	// Stage 2: let the single numerical kernel validate pairs, accumulate and finalize.
	result, err := compute(ctx, returns, targetPerPeriod, opts)
	if err != nil {
		return nil, err // Even a failure of annualization invalidates the entire batch.
	}
	// Stage 3: cover finalization and short/empty paths before publishing the artifact.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil // Defined and undefined summaries share this publication gate.
}

// ComputeDefault computes the per-period Sortino ratio with no annualization.
// It is the zero-Options shortcut; the caller still supplies every aligned MAR.
//
// Implementation:
//   - Stage 1: select Options{} (K=0), without changing the input slices.
//   - Stage 2: delegate admission, accumulation and rounding to Compute.
//   - Stage 3: return the canonical result and error unchanged.
//
// Behavior highlights:
//   - Retains Count, Valid and Reason, including both successful undefined states.
//   - Annualized is +0 and AnnualizedValid is false on every successful return.
//
// Inputs:
//   - ctx: non-nil active context; cancellation follows Compute.
//   - returns: finite read-only simple returns in per-period fractions.
//   - targetPerPeriod: finite read-only MAR fractions for the same periods and length.
//
// Returns:
//   - *Result: detached complete summary, or nil on error.
//   - error: nil on defined or undefined success.
//
// Errors:
//   - Same identities and precedence as Compute with Options{}; no additional checks.
//
// Determinism:
//   - Same ascending scan, paired-permutation invariance and nearest-even rounding as Compute.
//
// Complexity:
//   - Time O(n), Space O(1) for bounded binary64 and machine-int widths, including admission.
//   - The wrapper adds no history, input copy or separate numerical pass.
//
// Notes:
//   - Nil and empty are equivalent at length zero; nil never supplies a nonempty target.
//   - No input retention; concurrent calls on stable data are safe.
//
// AI-Hints:
//   - Use this entry point when no defensible annualization factor is available.
//   - Do not interpret the disabled annual payload as a measured zero.
func ComputeDefault(ctx context.Context, returns, targetPerPeriod []float64) (*Result, error) {
	return Compute(ctx, returns, targetPerPeriod, Options{}) // Preserve canonical admission and publication.
}

// ComputeWithAnnualization computes Sortino with an explicit periods-per-year policy.
// It reports the per-period score and, when requested and defined, independently rounded scaling.
//
// Implementation:
//   - Stage 1: place periodsPerYear in Options without converting rates or time units.
//   - Stage 2: delegate all validation and exact ratio calculations to Compute.
//   - Stage 3: return the complete artifact, preserving atomic failure semantics.
//
// Behavior highlights:
//   - Positive K enables sqrt(K) scaling; either signed zero disables it.
//   - Annualization uses the unrounded ratio, not a multiplication of Result.Value.
//   - Undefined per-period results remain undefined regardless of K.
//
// Inputs:
//   - ctx: non-nil active context; cancellation follows Compute.
//   - returns: finite read-only simple returns in per-period fractions.
//   - targetPerPeriod: finite read-only MAR fractions with identical periods and length.
//   - periodsPerYear: finite K >= 0; fractional positive frequencies are allowed.
//
// Returns:
//   - *Result: detached summary with independent Value and Annualized validity flags.
//   - error: nil on defined or undefined success; any failure returns nil Result.
//
// Errors:
//   - ErrInvalidOption for negative or nonfinite K, after context admission and before shape.
//   - ErrOverflow if either required exact coefficient exceeds the finite binary64 range.
//   - All other context and input errors retain the identities and order of Compute.
//
// Determinism:
//   - Bit-identical to Compute with Options{PeriodsPerYear: periodsPerYear}.
//
// Complexity:
//   - Time O(n), Space O(1) for fixed binary64/machine-int widths; no input copies.
//
// Notes:
//   - No implicit calendar; K=0 is intentionally accepted, not rejected as a missing policy.
//   - Store K and AnnualizationIIDScaling with reports when scaling is enabled.
//
// AI-Hints:
//   - Never feed an annual interest rate as a per-period MAR without explicit conversion.
//   - Annualization is a conditional reporting convention, not a serial-dependence correction.
//   - Always inspect both validity flags before consuming numeric fields.
func ComputeWithAnnualization(ctx context.Context, returns, targetPerPeriod []float64, periodsPerYear float64) (*Result, error) {
	return Compute(ctx, returns, targetPerPeriod, Options{PeriodsPerYear: periodsPerYear}) // No alternative estimator.
}
