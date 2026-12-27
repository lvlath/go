// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward exposes the canonical chronological admission boundary.
// This file fixes validation, allocation, cancellation and complete-result publication.
package walkforward

import "context"

// Split classifies one chronological train/calibration/test schedule without changing input order.
// It answers separately whether a forecast was issuable and whether its outcome can be scored
// within the same period, using the predetermined risk endpoint and final label availability.
// Implementation:
//   - Stage 1: Admit context, period structure, row count and representable result bytes;
//     validate all source rows in strict input order, even outside the schedule.
//   - Stage 2: Poll before allocation, allocate exactly len(rows) admissions, and fill them
//     in one classification pass using the fixed reason priority.
//   - Stage 3: Poll immediately before publishing the complete detached result.
//
// Behavior highlights:
//   - Equal Issue values always share a Role; Key and evidence may differ within the group.
//   - HorizonEnd and ready LabelAt must both be <= the assigned period end for CanScore.
//   - An embargo prevents new issuance and never extends a preceding maturity cutoff.
//
// Inputs:
//   - ctx: usable non-nil context; a typed-nil context with unusable methods is unsupported.
//   - rows: read-only observations, strictly ascending (Issue, Key), signed common time scale.
//     Missing timestamps are zero under false flags; ready zero timestamps are real times.
//   - window: three explicit nonempty ordered half-open intervals and positive MaxRows.
//
// Returns:
//   - Result: exact Window and detached original-index Rows; empty success is non-nil empty Rows.
//   - error: nil on success; all errors return Result{} with nil Rows and zero Window.
//
// Errors:
//   - ErrNilContext, then wrapped ctx.Err at entry, before any configuration validation.
//   - ErrWindow: invalid intervals; ErrLimit: invalid/exceeded MaxRows; ErrSize: payload range.
//   - ErrOrder, ErrMask, ErrTime: first malformed row in source order, in that per-row priority.
//   - Wrapped ctx.Err at later checkpoints, preserving cancellation/deadline classification.
//
// Determinism:
//   - Both passes visit ascending input indices; classification uses fixed ordered comparisons.
//   - Cancellation is checked at entry, at indices 0, 256, ... in each pass, before
//     allocation and before publication; earlier observed errors are not overwritten.
//
// Complexity:
//   - Time O(n), Space O(1) auxiliary plus O(n) output (4n payload bytes on supported gc targets).
//
// Notes:
//   - No timestamp arithmetic, input mutation, retained input references or internal concurrency.
//   - Each call owns a new output buffer; independent calls on stable input may run concurrently.
//   - MaxRows limits the complete input; byte representability cannot guarantee heap availability.
//   - For expanding or rolling windows call Split again with the next explicit schedule.
//   - For issue-only replay, supply LabelReady=false and LabelAt=0 for unresolved rows.
//     When final metadata arrives, call Split on a new snapshot; a previously fixed
//     Role/CanIssue projection is unchanged if the window and feature evidence are unchanged.
//   - Fit on Train/CanScore at TrainEnd, calibrate frozen forecasts on Calibration/CanScore
//     at CalibrationEnd, and evaluate only frozen Test forecasts with admitted targets.
//     Split does not fit a model, freeze forecasts, verify their origin, or register folds.
//
// AI-Hints:
//   - At issuance project only Role and CanIssue; never expose label metadata, CanScore or
//     outcome-dependent Reason to feature construction or the forecast decision path.
//   - Keep risk endpoints independent of early outcomes; preserve indices and gaps for scoring.
func Split(ctx context.Context, rows []Observation, window Window) (Result, error) {
	// Stage 1: a nil interface must be rejected before any context method call.
	if ctx == nil {
		return Result{}, ErrNilContext
	}
	// Pre-existing cancellation wins over malformed windows and rows.
	if err := checkContext(ctx); err != nil {
		return Result{}, err
	}
	// Admit schedule and resource requirements before reading any row.
	if err := validateWindow(window, len(rows)); err != nil {
		return Result{}, err
	}
	// Validate the entire source before spending memory on a result.
	if err := validateRows(ctx, rows); err != nil {
		return Result{}, err
	}
	// Stage 2: do not allocate if cancellation was observed after the validation pass.
	if err := checkContext(ctx); err != nil {
		return Result{}, err
	}
	// A single detached allocation also provides a non-nil empty slice for zero length.
	out := make([]Admission, len(rows))
	// Fill the private buffer; discard it entirely if classification is interrupted.
	if err := splitRows(ctx, rows, window, out); err != nil {
		return Result{}, err
	}
	// Stage 3: cancellation before publication invalidates the entire pending artifact.
	if err := checkContext(ctx); err != nil {
		return Result{}, err
	}
	// Publish the exact configuration and complete original-index result together.
	return Result{Window: window, Rows: out}, nil
}
