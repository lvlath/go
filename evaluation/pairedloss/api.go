// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines the public batch evaluation boundaries.
// This file adapts columns and rows to one exact scanner without transposition.
package pairedloss

import (
	"context"
	"fmt"
)

const (
	opScore     = "Score"
	opSummarize = "Summarize"
	opAddRows   = "AddRows"
)

// Score compares aligned actual, model and baseline vectors on their common mask.
// It publishes both the exact-pair summary and an original-index loss trace.
//
// Implementation:
//   - Stage 1: Admit context, all vector/mask lengths and trace payload size.
//   - Stage 2: Validate each row and accumulate both exact absolute errors.
//   - Stage 3: Round each row difference and the final metrics independently;
//     publish only a complete result after the final cancellation check.
//
// Behavior highlights:
//   - Nil masks mean all available; non-nil masks must match even if empty.
//   - Every available component must be finite, including on an unpaired row.
//   - An individual wide absolute loss is legal if the published fields round finite.
//
// Inputs:
//   - ctx: usable, non-nil context; typed-nil custom implementations are unsupported.
//   - actual, model, baseline: read-only, prealigned vectors of equal length,
//     identical target units, horizon and target version.
//   - actualValid, modelValid, baselineValid: independent optional availability masks.
//
// Returns:
//   - Result: detached Summary, RowDelta and Paired; empty success has non-nil empty slices.
//   - error: nil on success; any error returns Result{} with nil slices.
//
// Errors:
//   - ErrInput: nil context; ctx.Err(): cancellation at a documented poll.
//   - ErrShape: vector or mask mismatch before payload inspection.
//   - ErrRange: unrepresentable trace payload, rounded row delta or final metric.
//   - ErrValue: non-finite available component at the first failing row.
//
// Determinism:
//   - Increasing input index; actual/model/baseline validation before that row's delta.
//   - Coverage, ModelMAE, BaseMAE and Gain published in that order; ties to even.
//
// Complexity:
//   - Time O(n*W), Space O(n+W), W=34 fixed words; two output vectors, no transpose.
//
// Notes:
//   - Polls before shape admission, every 256 slots starting at zero, before
//     summary publication and immediately before returning success.
//   - Independent calls on stable inputs may run concurrently; no input retention.
//
// AI-Hints:
//   - Never reconstruct Gain from rounded MAEs or RowDelta.
//   - Use Summarize for a report that does not require individual row differences.
func Score(ctx context.Context, actual, model, baseline []float64,
	actualValid, modelValid, baselineValid []bool) (Result, error) {
	// Reject structural errors before constructing the row accessor or allocating output.
	if err := admitColumns(ctx, opScore, actual, model, baseline, actualValid, modelValid, baselineValid); err != nil {
		return Result{}, err
	}
	return score(ctx, len(actual), columnSource(actual, model, baseline, actualValid, modelValid, baselineValid))
}

// ScoreRows compares aligned row records without materializing column vectors.
// It has exactly the trace and publication semantics of Score for equivalent records.
//
// Implementation:
//   - Stage 1: Admit context and trace payload size.
//   - Stage 2: Borrow each record in original order through the shared scanner.
//   - Stage 3: Publish the same detached artifact as Score, or Result{} on failure.
//
// Behavior highlights:
//   - Nil and empty rows are successful empty batches; flags are always explicit.
//
// Inputs:
//   - ctx: usable non-nil context; rows: read-only aligned Row records.
//
// Returns:
//   - Result and error: same ownership, definition flags and failure law as Score.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrValue, ErrRange; no column shape errors.
//
// Determinism:
//   - Same row and component order and exact rounding as Score.
//
// Complexity:
//   - Time O(n*W), Space O(n+W), W=34; no adapter vector copies.
//
// Notes:
//   - A zero Row schedules an unavailable observation, not a valid zero forecast.
//
// AI-Hints:
//   - Prefer ScoreRows when a joined record already contains its three flags.
func ScoreRows(ctx context.Context, rows []Row) (Result, error) {
	if err := admitContext(ctx, opScore); err != nil {
		return Result{}, err
	}
	return score(ctx, len(rows), func(i int) Row { return rows[i] })
}

// ScoreZeroBaseline compares a model against an explicitly always-available zero forecast.
// It avoids allocating a baseline column for targets such as decimal returns or residuals.
//
// Implementation:
//   - Stage 1: Admit context and the actual/model vectors and masks.
//   - Stage 2: Supply exact +0 and true for the baseline at every scheduled index.
//   - Stage 3: Delegate to the canonical trace scanner and publication boundary.
//
// Behavior highlights:
//   - BaselineCount equals Scheduled, even for unavailable actuals or model forecasts.
//
// Inputs:
//   - ctx: usable non-nil context; actual, model: equal-length read-only vectors.
//   - actualValid, modelValid: nil or equal-length independent masks.
//
// Returns:
//   - Result: identical to Score with an all-zero baseline and nil baseline mask.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrShape, ErrValue, ErrRange under Score's precedence.
//
// Determinism:
//   - Same index order and bitwise result as the explicit baseline representation.
//
// Complexity:
//   - Time O(n*W), Space O(n+W), W=34; no additional O(n) baseline allocation.
//
// Notes:
//   - Zero is a domain-selected comparator, not an imputation or forecast fallback.
//
// AI-Hints:
//   - Use Score if baseline availability differs by row or a nonzero baseline is required.
func ScoreZeroBaseline(ctx context.Context, actual, model []float64,
	actualValid, modelValid []bool) (Result, error) {
	if err := admitContext(ctx, opScore); err != nil {
		return Result{}, err
	}
	if !modelShape(actual, model, actualValid, modelValid) {
		return Result{}, fmt.Errorf("%s vector/mask lengths: %w", opScore, ErrShape)
	}
	return score(ctx, len(actual), columnSource(actual, model, nil, actualValid, modelValid, nil))
}

// Summarize evaluates aligned forecast columns without allocating a row trace.
// It computes the same exact summary as Accumulator.Add followed by Summary.
//
// Implementation:
//   - Stage 1: Admit context and all vector/mask lengths.
//   - Stage 2: Scan rows into a private exact accumulator without rounding RowDelta.
//   - Stage 3: Round the final summary and recheck context before publication.
//
// Behavior highlights:
//   - A wide individual row delta is legal; only summary fields must round finite.
//
// Inputs:
//   - ctx, actual, model, baseline and masks: same alignment and admission as Score.
//
// Returns:
//   - Summary: complete scalar evidence, or Summary{} on any error.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrShape, ErrValue; ErrRange for final publication.
//
// Determinism:
//   - Same row order; identical Summary bits to Score whenever both succeed.
//
// Complexity:
//   - Time O(n*W), Space O(W), W=34; no row history or trace allocation.
//
// Notes:
//   - This explicit summary boundary is not a fallback after failed Score.
//
// AI-Hints:
//   - Select it before the scan if no downstream resampling or row diagnostics are needed.
func Summarize(ctx context.Context, actual, model, baseline []float64,
	actualValid, modelValid, baselineValid []bool) (Summary, error) {
	if err := admitColumns(ctx, opSummarize, actual, model, baseline, actualValid, modelValid, baselineValid); err != nil {
		return Summary{}, err
	}
	return summarize(ctx, len(actual), columnSource(actual, model, baseline, actualValid, modelValid, baselineValid))
}

// SummarizeRows evaluates aligned records using the same summary-only kernel as Summarize.
// It does not allocate a trace, transpose records or round individual row deltas.
//
// Implementation:
//   - Stage 1: Admit context.
//   - Stage 2: Borrow records in index order and accumulate exact losses.
//   - Stage 3: Publish a complete summary after final rounding and context checks.
//
// Behavior highlights:
//   - An empty input is a successful undefined Summary with zero counts.
//
// Inputs:
//   - ctx: usable non-nil context; rows: read-only aligned records with explicit flags.
//
// Returns:
//   - Summary and error: same scalar publication contract as Summarize.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrValue, ErrRange; no column shape errors.
//
// Determinism:
//   - Equivalent to Summarize for equivalent records.
//
// Complexity:
//   - Time O(n*W), Space O(W), W=34; no input-sized workspace.
//
// Notes:
//   - Does not expose an accumulator for continuation; use AddRows for that purpose.
//
// AI-Hints:
//   - Do not silently substitute this method for ScoreRows when a trace is required.
func SummarizeRows(ctx context.Context, rows []Row) (Summary, error) {
	if err := admitContext(ctx, opSummarize); err != nil {
		return Summary{}, err
	}
	return summarize(ctx, len(rows), func(i int) Row { return rows[i] })
}

// admitContext rejects a missing context before inspecting any caller payload.
// Cancellation retains its original error identity; time/space O(1) apart from the context implementation.
func admitContext(ctx context.Context, op string) error {
	if ctx == nil {
		return fmt.Errorf("%s context: %w", op, ErrInput)
	}
	return ctx.Err()
}

// admitColumns validates all lengths before exposing any row to the scanner.
// Shape inspection costs O(1) and never reads a numeric element.
func admitColumns(ctx context.Context, op string, actual, model, baseline []float64,
	av, mv, bv []bool) error {
	if err := admitContext(ctx, op); err != nil {
		return err
	}
	if !modelShape(actual, model, av, mv) || len(baseline) != len(actual) || !maskFits(bv, len(actual)) {
		return fmt.Errorf("%s vector/mask lengths: %w", op, ErrShape)
	}
	return nil
}

// modelShape admits the two columns common to explicit and zero-baseline evaluation.
// It checks only lengths in O(1) time/space; baseline admission belongs to admitColumns.
func modelShape(actual, model []float64, av, mv []bool) bool {
	return len(model) == len(actual) && maskFits(av, len(actual)) && maskFits(mv, len(actual))
}

// maskFits accepts absent masks or masks with the exact admitted grid length.
// A non-nil empty mask is not equivalent to nil for a nonempty grid; O(1).
func maskFits(mask []bool, n int) bool { return mask == nil || len(mask) == n }

// available reads one admitted mask position, treating only nil as universal availability.
// Its caller has already established bounds; O(1) time and space.
func available(mask []bool, i int) bool { return mask == nil || mask[i] }

// columnSource adapts admitted columns to the canonical Row representation in O(1) per row.
// A nil baseline at a nonempty index is reachable only through ScoreZeroBaseline.
func columnSource(actual, model, baseline []float64, av, mv, bv []bool) func(int) Row {
	return func(i int) Row {
		// Preserve independent flags; the common validator decides whether payloads participate.
		r := Row{Actual: actual[i], Model: model[i], ActualValid: available(av, i), ModelValid: available(mv, i), BaselineValid: true}
		// Explicit Score/Summarize admission excludes a missing baseline on nonempty grids.
		if baseline != nil {
			r.Baseline, r.BaselineValid = baseline[i], available(bv, i)
		}
		return r
	}
}
