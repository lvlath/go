// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore exposes the canonical binary scoring boundary.
// This file fixes admission precedence and atomic publication without alternative mathematics.
package forecastscore

import "context"

// ScoreBinary compares two frozen probabilities of the same binary event.
// It separates original-index coverage, exact paired Brier gain and calibration.
// Implementation:
//   - Stage 1: Admit context, bin count and combined representable payload;
//     validate every available probability before allocating result buffers.
//   - Stage 2: Scan independent masks, accumulate exact grid probabilities,
//     squared residuals and separate bin counts/sums on the full intersection.
//   - Stage 3: Finalize both histograms and each exact ratio independently;
//     poll cancellation before publishing the complete detached result.
//
// Behavior highlights:
//   - All parameters are explicit. There is no default or automatically fitted baseline.
//   - Changing bins changes calibration evidence, not the cohort, Brier, Mean, or Gain.
//     For a fixed cohort stress audit, copy rows and replace only available Baseline
//     payloads; retain all masks, including the original reference availability.
//   - An empty common cohort is valid but undefined, with +0 metrics and full histograms.
//   - Gain is not the difference of rounded Brier; ECE is not a sum of rounded bin means.
//
// Inputs:
//   - ctx: usable non-nil context; typed-nil contexts with unusable methods are unsupported.
//   - rows: read-only aligned binary outcomes and two independently masked probabilities;
//     every available probability must be finite and in the closed unit interval.
//   - bins: explicit count in [1, MaxBins], equal-width intervals per side.
//
// Returns:
//   - Result: caller-owned Included and independent Model/Baseline Bins; all scalars
//     use the common cohort except independent coverage counts.
//   - error: nil on success; any failure returns Result{} without partial slices.
//
// Errors:
//   - ErrNilContext, then existing ctx.Err(), then ErrBins and ErrSize at admission.
//   - ErrNaNInf or ErrProbability for the first available invalid field in row order.
//   - ctx.Err() at subsequent checkpoints, preserving errors.Is identity.
//
// Determinism:
//   - Ascending rows in both passes; Model before Baseline at validation.
//   - Exact bin membership and independent nearest-even rounding with positive zeros.
//   - Polls before allocation, at indices 0,256,... in each row pass, at 0,64,...
//     in each side's bin pass, and immediately before returning success.
//
// Complexity:
//   - Time O(n+b) at fixed binary64/int width; for variable width W, two wide
//     squares per common row and O(b) rational publications incur M(W) and division costs.
//   - Auxiliary O(b*W) bits; detached output O(n+b), no input-sized copy.
//
// Notes:
//   - Input mutation during the call is unsupported; independent calls are safe.
//   - Resource admission checks representability, not guaranteed system memory.
//   - Cancellation after the final successful poll does not revoke the result.
//
// AI-Hints:
//   - Use the same cohort for comparisons, freeze the historical baseline before test,
//     and keep a separate zero stress comparison. Never substitute ECE for Brier.
//   - Check Included index by index when comparing reports; equal Paired counts
//     alone cannot establish that two cohorts contain the same observations.
//   - Pool disjoint periods with identical event definitions by replaying original
//     rows. Even count-weighted ECE is not generally the ECE of a pooled histogram.
//   - The facade neither checks issue/label provenance nor computes a ranking score;
//     use chronological admission and a separate, predeclared ranking evaluation.
func ScoreBinary(ctx context.Context, rows []BinaryRow, bins int) (Result, error) {
	// Nil interfaces cannot be queried for cancellation.
	if ctx == nil {
		return Result{}, ErrNilContext
	}
	// Existing cancellation wins over configuration and data errors.
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	// Admit all output and work payload dimensions before scanning values.
	if err := validateShape(bins, len(rows)); err != nil {
		return Result{}, err
	}
	// Check every available probability even outside the common mask.
	if err := validateRows(ctx, rows); err != nil {
		return Result{}, err
	}
	// Avoid allocating after cancellation during or immediately after preflight.
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	// The single kernel owns all private work and final publication checks.
	return scoreBinary(ctx, rows, bins)
}
