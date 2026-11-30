// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands exposes the canonical batch calculation and explicit estimator facades.
// This file owns validation precedence and result publication, not window mathematics.
package bbands

import "context"

const (
	// classicPeriod counts twenty consecutive observations, not calendar days.
	classicPeriod = 20
	// classicMultiplier selects two standard deviations on each side of the mean.
	classicMultiplier = 2.0
)

// Compute calculates current-inclusive Bollinger Bands and their two derivatives.
// Every complete window uses an arithmetic mean and explicit DDOF, with derivatives
// formed from unrounded central quantities rather than displayed band values.
//
// Implementation:
//   - Stage 1: Check context, options, then the entire finite input in index order.
//   - Stage 2: Allocate five channels and three masks, independent of Period.
//   - Stage 3: Reduce each complete window using exact centered arithmetic.
//   - Stage 4: Round defined channels, check cancellation and publish atomically.
//
// Behavior highlights:
//   - Warmup and undefined derivatives are positive zero with false masks.
//   - PercentB is not clamped. Bandwidth is a ratio, not a percentage.
//   - Nil and empty x produce non-nil empty slices after option validation.
//   - Period>len(x) produces all-warmup output but still validates every observation.
//
// Inputs:
//   - ctx: required context; cancellation/deadline errors propagate unchanged.
//   - x: ordered finite observations, including negative and zero values; read-only.
//   - opts: explicit window length, denominator correction, positive multiplier.
//
// Returns:
//   - *Result: detached, caller-owned channels and masks, each of length len(x).
//   - error: nil on success; otherwise the result is nil, including after partial computation.
//
// Errors:
//   - ErrNilContext: ctx is nil; checked before options or input access.
//   - ErrInvalidOption: period, DDOF or multiplier fails validation.
//   - ErrNonFinite: an observation is NaN or either infinity, including during warmup.
//   - ErrOverflow: result payload size or a defined exact channel exceeds its supported range.
//   - ctx.Err(): cancellation or deadline expiration observed during execution.
//
// Determinism:
//   - Validation and window traversal use ascending input indices; channels are rounded nearest-even.
//
// Complexity:
//   - Time O(n + max(0,n-P+1)*P) bounded-width arithmetic operations, n=len(x), P=opts.Period.
//   - Space O(n) for the result and O(1) bounded numeric workspace for fixed binary64/int widths.
//     Arbitrary-width operations and temporary allocations have nontrivial constant costs.
//
// Notes:
//   - Concurrent calls may share immutable inputs; mutation during Compute is unsupported.
//   - The caller verifies timestamps, gaps, observation availability and units.
//   - Cancellation and an input error discovered concurrently follow first-observed precedence.
//
// AI-Hints:
//   - Use individual masks; never reconstruct ratios from rounded bands.
//   - Do not add implicit defaults or silently restrict validation to complete windows.
func Compute(ctx context.Context, x []float64, opts Options) (*Result, error) {
	// Stage 1: Reject missing or already canceled context before inspecting data.
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Validate the estimator before history traversal, including empty histories.
	if err := validateOptions(opts); err != nil {
		return nil, err
	}
	// Validate the entire history before any window can fail with arithmetic overflow.
	if err := validateHistory(ctx, x); err != nil {
		return nil, err
	}
	// Stage 2: Reserve detached aligned outputs; no allocation depends on an oversized period.
	result, err := allocateResult(len(x))
	if err != nil {
		return nil, err
	}
	// Stage 3: An incomplete history needs no numerical workspace; zero values encode warmup.
	if opts.Period <= len(x) {
		if err := computeWindows(ctx, x, opts, result); err != nil {
			return nil, err // Discard the private, possibly partially populated result.
		}
	}
	// Stage 4: Observe cancellation even on empty or all-warmup histories before publication.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil // Transfer ownership only after all checks succeed.
}

// ComputePopulation calculates bands using population variance (denominator P).
// It describes dispersion of the observed window itself without a sample correction.
//
// Implementation:
//   - Stage 1: Select DDOF=0, retaining the caller's period and multiplier.
//   - Stage 2: Delegate validation, exact computation and publication to Compute.
//
// Behavior highlights:
//   - P=1 is valid; zero dispersion masks PercentB but not positive-center Bandwidth.
//   - All five channels and all three masks are returned without projection.
//
// Inputs:
//   - ctx: non-nil context, checked by Compute before other inputs.
//   - x: read-only finite ordered observations in uniform units.
//   - period: positive number of current-inclusive observations.
//   - multiplier: finite positive standard-deviation multiplier.
//
// Returns:
//   - *Result: detached aligned batch result, or nil on any error.
//
// Errors:
//   - Identical categories and precedence to Compute with DDOF=0.
//
// Determinism:
//   - Bit-identical to Compute with the corresponding explicit Options.
//
// Complexity:
//   - Time O(n + max(0,n-P+1)*P), Space O(n) plus bounded numeric scratch.
//
// Notes:
//   - This wrapper does not select a period, alter units or discard diagnostics.
//
// AI-Hints:
//   - Use ComputeSample for a denominator of P-1; do not rescale rounded bands.
func ComputePopulation(ctx context.Context, x []float64, period int, multiplier float64) (*Result, error) {
	// Select only the estimator; Compute owns every validation and numerical decision.
	return Compute(ctx, x, Options{Period: period, DDOF: populationDDOF, Multiplier: multiplier})
}

// ComputeSample calculates bands using sample variance (denominator P-1).
// It makes the degrees-of-freedom correction explicit when comparing window estimates.
//
// Implementation:
//   - Stage 1: Select DDOF=1, retaining the caller's period and multiplier.
//   - Stage 2: Delegate validation, exact computation and publication to Compute.
//
// Behavior highlights:
//   - P must be at least two, even for an empty input.
//   - The correction applies to variance, not the center or the derivative masks.
//
// Inputs:
//   - ctx: non-nil context, checked by Compute before other inputs.
//   - x: read-only finite ordered observations in uniform units.
//   - period: number of current-inclusive observations, at least two.
//   - multiplier: finite positive standard-deviation multiplier.
//
// Returns:
//   - *Result: detached aligned batch result, or nil on any error.
//
// Errors:
//   - Identical categories and precedence to Compute with DDOF=1.
//
// Determinism:
//   - Bit-identical to Compute with the corresponding explicit Options.
//
// Complexity:
//   - Time O(n + max(0,n-P+1)*P), Space O(n) plus bounded numeric scratch.
//
// Notes:
//   - This does not assert independent observations or a predictive confidence interval.
//
// AI-Hints:
//   - Do not substitute population variance for P=1 or reconstruct sample bands from rounded output.
func ComputeSample(ctx context.Context, x []float64, period int, multiplier float64) (*Result, error) {
	// Preserve the explicit P-1 policy through the canonical facade.
	return Compute(ctx, x, Options{Period: period, DDOF: sampleDDOF, Multiplier: multiplier})
}

// ComputeClassic selects the conventional 20-observation, two-sigma population bands.
// It is an explicit convenience preset for callers who want that particular configuration.
//
// Implementation:
//   - Stage 1: Select P=20, DDOF=0 and k=2.
//   - Stage 2: Delegate to ComputePopulation and ultimately Compute.
//
// Behavior highlights:
//   - The first nineteen positions remain masked; shorter histories are entirely warmup.
//   - It does not introduce defaults into Compute or reinterpret zero-valued Options.
//
// Inputs:
//   - ctx: non-nil context, checked before observations.
//   - x: read-only finite ordered observations in uniform units.
//
// Returns:
//   - *Result: detached aligned batch result, or nil on any error.
//
// Errors:
//   - ErrNilContext, ErrNonFinite, ErrOverflow and ctx.Err(), as in Compute.
//
// Determinism:
//   - Bit-identical to Compute(ctx, x, Options{Period: 20, DDOF: 0, Multiplier: 2}).
//
// Complexity:
//   - Time O(n) for this fixed period of twenty; Space O(n) plus bounded numeric scratch.
//     This is a fixed-window specialization of the O(nP) batch kernel, not a rolling recurrence.
//
// Notes:
//   - Twenty observations need not represent twenty calendar days.
//
// AI-Hints:
//   - Use Compute for nonclassic policies; two sigma does not guarantee future price coverage.
func ComputeClassic(ctx context.Context, x []float64) (*Result, error) {
	// Express the complete preset through the existing population facade.
	return ComputePopulation(ctx, x, classicPeriod, classicMultiplier)
}
