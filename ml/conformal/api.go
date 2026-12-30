// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal exposes the canonical split-conformal calibration boundary.
// This file fixes admission order and offers projections of the canonical results.
package conformal

import "context"

// Fit calibrates a frozen regression rule on a separate labeled sample.
// It selects a nonnegative, outward-rounded order statistic without changing the base forecasts.
//
// Implementation:
//   - Stage 1: admit context, explicit plan and nonempty count; calculate the exact rank,
//     check representable scratch bytes and validate every row in ascending order,
//     checking its bounds before its target.
//   - Stage 2: compute the outward-rounded one-sided scores for the admitted one-based rank;
//     sort only the private score buffer and count the selected radius's ties.
//   - Stage 3: publish the immutable value model and detached diagnostics after a final context check.
//
// Behavior highlights:
//   - The same nonnegative score handles points [p,p] and closed intervals [l,u].
//   - An unavailable rank is a successful model with Finite=false, not a numeric error.
//   - Even an unavailable rank requires valid, numerically representable scores for all rows.
//
// Inputs:
//   - ctx: active non-nil context; typed-nil implementations with unusable methods are unsupported.
//   - examples: caller-owned, nonempty, read-only calibration rows in a common target scale.
//   - plan: explicit exact error fraction and positive row limit, also used by Apply.
//
// Returns:
//   - *FitResult: detached diagnostics and constant-size Calibration; nil on any error.
//
// Errors:
//   - ErrNilContext, then ctx.Err() at entry, then ErrPlan, ErrEmpty and ErrBudget.
//   - ErrBounds, ErrValue: first malformed row; bounds precede target within that row.
//   - ErrNumeric: first unrepresentable score, only after complete input validation.
//   - ctx.Err(): cancellation/deadline at later checkpoints; no partial result is published.
//
// Determinism:
//   - Rows are validated and scored in input order; scores are ordered numerically ascending.
//   - Equal scores are counted, not interpolated; relative order of identical scores is immaterial.
//   - Cancellation is observed at phase boundaries, every 256 rows and around the standard sort.
//
// Complexity:
//   - Time O(n log n), Space O(n) scratch (8n payload bytes) plus O(1) model and diagnostics.
//
// Notes:
//   - Inputs are borrowed for the call only; concurrent mutation is unsupported.
//   - Independent calls on stable inputs are safe. The standard sort is not interruptible.
//   - The row/byte budget checks representability, not actual heap availability.
//
// AI-Hints:
//   - Freeze model weights, transforms, target definition and cohort before calibration.
//   - Do not substitute a maximum residual for Rank=Count+1, or mask ErrNumeric as Finite=false.
//   - Exchangeability implies marginal coverage, not coverage on selected trades or specific weeks.
func Fit(ctx context.Context, examples []Example, plan Plan) (*FitResult, error) {
	// Admit context first so a pre-existing cancellation wins over malformed inputs.
	if err := admitContext(ctx); err != nil {
		return nil, err
	}
	// Admit the plan and count together, then compute the exact rank without
	// touching row data. No score arithmetic or allocation occurs in this phase.
	k, err := plan.Rank(len(examples))
	if err != nil {
		return nil, err
	}
	// Check the complete scratch payload before reading or allocating scores.
	if err := budget(len(examples), plan.MaxRows, scoreBytes); err != nil {
		return nil, err
	}
	// Complete the entire validation phase before any score arithmetic can fail.
	if err := validateExamples(ctx, examples); err != nil {
		return nil, err
	}
	// Delegate score, sort and publication to the sole numerical kernel.
	return fit(ctx, examples, plan, k)
}

// Apply expands frozen forecasts by the immutable calibrated radius.
// It preserves original input order and validates every prediction even when no finite interval is available.
//
// Implementation:
//   - Stage 1: admit context, fitted model, row count, byte budget and all prediction bounds.
//   - Stage 2: for a finite model, allocate detached intervals and round each endpoint outward;
//     otherwise retain Count without allocating an interval payload.
//   - Stage 3: check cancellation before publishing the complete result.
//
// Behavior highlights:
//   - Finite=false yields nil Intervals; a finite empty batch yields a non-nil empty slice.
//   - Radius=0 preserves every endpoint numerically, canonicalizing negative zero.
//   - No inward correction, implicit clipping, or replacement of arithmetic errors is allowed.
//
// Inputs:
//   - ctx: active non-nil context, with usable methods.
//   - model: value copy of a Calibration returned by successful Fit; zero is invalid.
//   - predictions: caller-owned, read-only finite ordered bounds in the calibrated target scale.
//
// Returns:
//   - *IntervalResult: original-order detached intervals, or explicit unavailable status; nil on error.
//
// Errors:
//   - ErrNilContext, then ctx.Err() at entry, then ErrModel and ErrBudget.
//   - ErrBounds: first invalid prediction, before any endpoint arithmetic.
//   - ErrNumeric: first unrepresentable endpoint (lower before upper within a row).
//   - ctx.Err(): cancellation/deadline at subsequent checkpoints.
//
// Determinism:
//   - Both passes use increasing row indices; lower is computed before upper.
//   - Context is polled at phase boundaries and every 256 rows in each pass.
//
// Complexity:
//   - Time O(m), Space O(1) auxiliary plus O(m) output (16m payload bytes) if finite;
//     unavailable results use O(1) space, including metadata.
//
// Notes:
//   - Each call owns its output; no predictions or result buffers are retained by model.
//   - Concurrent read-only calls may share the model and stable input slices.
//
// AI-Hints:
//   - Test err first, then Finite or At's boolean; a zero radius can be a real finite result.
//   - Never interpret a forecast interval as an execution limit or conditional risk guarantee.
func Apply(ctx context.Context, model Calibration, predictions []Bounds) (*IntervalResult, error) {
	// Context admission precedes inspection of model fields or prediction data.
	if err := admitContext(ctx); err != nil {
		return nil, err
	}
	// Recheck the private fitted-state invariants, including unavailable models.
	if !validModel(model) {
		return nil, ErrModel
	}
	// Enforce the same model-owned limit for both finite and unavailable results.
	if err := budget(len(predictions), model.limit, boundsBytes); err != nil {
		return nil, err
	}
	// A later malformed bound takes priority over earlier endpoint overflow.
	if err := validatePredictions(ctx, predictions); err != nil {
		return nil, err
	}
	// Delegate all numerical expansion and result publication to one kernel.
	return apply(ctx, model, predictions)
}

// ApplyOne expands a single base interval using the canonical batch operation.
// It projects the first interval and availability flag without requiring a caller-managed slice.
//
// Implementation:
//   - Stage 1: form a one-row batch containing prediction.
//   - Stage 2: delegate all admission, arithmetic and cancellation checks to Apply.
//   - Stage 3: project At(0), preserving the distinction between zero and unavailable.
//
// Behavior highlights:
//   - A valid unavailable model returns Bounds{}, false, nil; errors return false and a non-nil error.
//
// Inputs:
//   - ctx: active non-nil context; model: fitted Calibration value.
//   - prediction: finite ordered closed bounds in the calibrated target units.
//
// Returns:
//   - Bounds, bool, error: detached endpoint values, availability and unchanged Apply error.
//
// Errors:
//   - Same classes and priority as Apply on one row; row errors identify index zero.
//
// Determinism:
//   - Identical to a single-row Apply followed by At(0).
//
// Complexity:
//   - Time O(1), Space O(1), including the canonical one-row result allocation.
//
// Notes:
//   - For many forecasts use Apply once, rather than repeatedly allocating single-row results.
//
// AI-Hints:
//   - Never discard the availability boolean; [0,0] can be a valid interval.
func ApplyOne(ctx context.Context, model Calibration, prediction Bounds) (Bounds, bool, error) {
	// Keep all validation and outward arithmetic in the batch facade.
	result, err := Apply(ctx, model, []Bounds{prediction})
	if err != nil {
		return Bounds{}, false, err
	}
	// At supplies the canonical nil/unavailable semantics without duplicating them.
	bounds, ok := result.At(0)
	return bounds, ok, nil
}

// ApplyPoint expands a scalar regression forecast into a closed conformal interval.
// It represents the scalar as [p,p] and delegates to ApplyOne without a different score policy.
//
// Implementation:
//   - Stage 1: construct equal endpoints in the original target units.
//   - Stage 2: call ApplyOne, which admits and expands the bounds through Apply.
//   - Stage 3: forward the interval, availability and error unchanged.
//
// Behavior highlights:
//   - A finite zero-radius model returns the original point, not an unavailable result.
//
// Inputs:
//   - ctx: active non-nil context; model: fitted Calibration value.
//   - prediction: finite scalar in the calibrated target units.
//
// Returns:
//   - Bounds, bool, error: interval and availability, or the unchanged canonical error.
//
// Errors:
//   - Same as ApplyOne; a non-finite scalar is ErrBounds after higher-priority admission.
//
// Determinism:
//   - Exactly ApplyOne on equal endpoints.
//
// Complexity:
//   - Time O(1), Space O(1), including the single-row batch.
//
// Notes:
//   - Use Apply for an existing slice of forecasts or ApplyOne for a quantile interval.
//
// AI-Hints:
//   - Do not use this wrapper to collapse an existing asymmetric base interval to its midpoint.
func ApplyPoint(ctx context.Context, model Calibration, prediction float64) (Bounds, bool, error) {
	return ApplyOne(ctx, model, Bounds{Lower: prediction, Upper: prediction})
}
