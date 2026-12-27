// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore exposes the canonical binary scoring boundary.
// This file fixes admission precedence and atomic publication without alternative mathematics.
package forecastscore

import "context"

// ScoreBinary compares two frozen probabilities of the same binary event.
// It separates original-index availability, exact paired squared loss and reliability evidence.
//
// What:
//   - Evaluate both forecasts on the intersection of ModelValid, BaselineValid and EventValid.
//
// Why:
//   - Expose accuracy, calibration and coverage separately so a missing prediction or a low
//     rare-event score cannot silently change the evaluation population.
//
// Implementation:
//   - Stage 1: Check the context interface and its current error, admit bin count and combined
//     payload size, then validate every available probability before allocating output.
//   - Stage 2: Traverse the original indices and count the independent masks; accumulate exact
//     probability sums, squared residuals and independent per-side bin statistics only on the
//     full intersection.
//   - Stage 3: Finalize both reports, compute Gain from the exact squared-sum difference, and
//     check context again before publishing detached slices.
//
// Behavior highlights:
//   - There is one numerical policy; all three inputs are explicit. No default bin count,
//     clipping, implicit reference, or calibration fit is performed.
//   - Changing bins changes the partition and ECE, not Included, counts, Mean, Brier, Observed
//     or Gain.
//   - No pairs is valid: Defined is false, divisive metrics are positive zero and both
//     histograms retain their requested shape.
//
// Inputs:
//   - ctx: usable, non-nil context; never pass a typed-nil implementation with unusable
//     methods.
//   - rows: read-only scheduled observations in caller-defined order; available probabilities
//     must be finite in [0,1] and describe the same event/horizon/version.
//   - bins: number of equal-width intervals per report, in [1, MaxBins]; final interval
//     includes one.
//
// Returns:
//   - Result: caller-owned Included and distinct Model.Bins and Baseline.Bins; independent
//     coverage counts and common-cohort scores.
//   - error: nil on success; on every failure the entire result is Result{}, including nil
//     slices.
//
// Errors:
//   - ErrNilContext, entry ctx.Err(), ErrBins, ErrSize, in that order.
//   - ErrNaNInf or ErrProbability: first invalid available field in original row order, Model
//     before Baseline, wrapped with its index and name.
//   - ctx.Err(): returned unchanged at later checkpoints; use errors.Is to classify.
//
// Determinism:
//   - Ascending row order in both passes; Model before Baseline; ascending bins independently
//     per side.
//   - Exact represented binary64 membership and independently rounded ratios, nearest-even,
//     canonical positive zero.
//   - Poll entry, before allocation, at indices 0,256,... in each row pass, 0,64,... in each
//     bin pass, and immediately before success.
//
// Complexity:
//   - Time O(n+b) for n rows and b bins at fixed binary64/int width. In a variable-width model
//     with W-bit operands, O(n + k*M(W) + b*(W + R(W))), k=Paired, M wide multiplication and R
//     rational reduction/division/publication cost.
//   - Auxiliary O(b*W) bits plus bounded scratch; detached output O(n+b); no input-sized copy.
//
// Notes:
//   - No input retention, sorting, model fitting or provenance validation. Independent calls on
//     stable inputs are safe; concurrent input mutation is unsupported.
//   - Resource admission bounds representability, not available heap; cancellation after the
//     final poll does not revoke a result.
//
// Nilability:
//   - Result is a value, not a pointer; check error then Defined. IsNil on *Result checks
//     pointer identity only.
//
// AI-Hints:
//   - Never derive Gain by subtracting published Briers or ECE from published bin means.
//   - To compare a zero stress reference, copy rows, replace only available Baseline payloads
//     and keep every validity flag; verify Included element by element.
//   - Freeze historical frequencies before test, replay original rows to pool disjoint periods,
//     and measure ranking separately. Even count-weighted ECE is not generally pooled ECE.
func ScoreBinary(ctx context.Context, rows []BinaryRow, bins int) (Result, error) {
	// Nil interfaces cannot be queried for cancellation.
	if ctx == nil {
		return Result{}, ErrNilContext // No context method may be invoked.
	}
	// Existing cancellation wins over configuration and data errors.
	if err := ctx.Err(); err != nil {
		return Result{}, err // Preserve the original cancellation or deadline cause.
	}
	// Admit all output and work payload dimensions before scanning values.
	if err := validateShape(bins, len(rows)); err != nil {
		return Result{}, err // Reject invalid bins or size without inspecting rows.
	}
	// Check every available probability even outside the common mask.
	if err := validateRows(ctx, rows); err != nil {
		return Result{}, err // Preflight failed; no public buffers were allocated.
	}
	// Avoid allocating after cancellation during or immediately after preflight.
	if err := ctx.Err(); err != nil {
		return Result{}, err // Do not allocate after observing cancellation.
	}
	// The single kernel owns all private work and final publication checks.
	return scoreBinary(ctx, rows, bins)
}
