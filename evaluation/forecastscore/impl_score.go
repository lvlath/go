// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore implements the common-mask scan and complete publication.
// This file owns coverage counters, independent histogram finalization and cancellation.
package forecastscore

import "context"

// scoreBinary executes the admitted two-sided scoring operation.
// The same original-index intersection drives both independent numerical reports.
// Implementation:
//   - Stage 1: allocate detached slices, stable accumulators and private workspace.
//   - Stage 2: count the mask lattice and add the exact paired operands on both sides.
//   - Stage 3: finalize both histograms, round prevalence and signed gain, then poll
//     before publishing; discard all pending output on an observed cancellation.
//
// Behavior highlights: missing components are counted but never imputed; empty
// cohorts still allocate the requested output shapes and finalize both bin passes.
// Inputs: stable validated rows, admitted bins and usable context.
// Returns: complete Result or Result{} on any cancellation.
// Determinism: original row order, Model then Baseline, ascending bins.
// Complexity: O(n+b) fixed-width work, O(b*W) private bits and O(n+b) output.
// AI-Hints: do not move publication before the final context check.
func scoreBinary(ctx context.Context, rows []BinaryRow, bins int) (Result, error) {
	// Allocate each output slice separately; make preserves non-nil empty Included.
	out := Result{
		Rows: len(rows), Included: make([]bool, len(rows)),
		Model: Report{Bins: make([]Bin, bins)}, Baseline: Report{Bins: make([]Bin, bins)},
	}
	// Allocate exact bins at final size before storing any wide integer.
	model := sideAccumulator{bins: make([]binAccumulator, bins)}
	baseline := sideAccumulator{bins: make([]binAccumulator, bins)}
	// Reuse one private scratch workspace across both sides and finalization.
	var work binaryWorkspace
	work.init(bins)
	for i := range rows {
		// Poll before touching the next logical block of source rows.
		if i%rowPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err
			}
		}
		// countRow consults only flags; numeric fields remain unread if unpaired.
		row := &rows[i]
		if !countRow(&out, row) {
			continue
		}
		// Mark the full intersection at its original index and read the known event.
		out.Included[i] = true
		if row.Event {
			out.Events++
		}
		// Both sides see exactly the same event and cohort.
		work.add(&model, row.Model, row.Event)
		work.add(&baseline, row.Baseline, row.Event)
	}
	// Even empty cohorts pass through both bin finalizations and cancellation polls.
	if err := work.finalize(ctx, &model, &out.Model, out.Paired); err != nil {
		return Result{}, err
	}
	if err := work.finalize(ctx, &baseline, &out.Baseline, out.Paired); err != nil {
		return Result{}, err
	}
	// Guard every division; undefined values retain their positive-zero initialization.
	if out.Paired > 0 {
		out.Defined = true
		out.Observed = work.frequency(out.Events, out.Paired)
		// Subtract exact squared sums before division or any binary64 publication.
		work.gain.Sub(&baseline.squares, &model.squares)
		out.Gain = work.rounded(&work.gain, out.Paired, squaredShift)
	}
	// No partially accumulated or rounded result can escape after observed cancellation.
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	return out, nil
}

// countRow updates independent availability and intersection counts from flags only.
// The returned flag is the sole admission decision for both numerical reports.
// Implementation: count each forecast, gate target counts and then test the full intersection.
// Inputs: private result and one stable row; no numeric or outcome payload is read.
// Returns: true precisely for the full intersection, incrementing Paired once.
// Determinism: the same three booleans always contribute the same count increments.
// Complexity: O(1) time and space; no allocations.
// Notes: all counters are bounded by len(rows), already represented by int.
// AI-Hints: EventValid gates target counts, not the independent forecast counts.
func countRow(out *Result, row *BinaryRow) bool {
	// Count each forecast irrespective of the other two masks.
	if row.ModelValid {
		out.Models++
	}
	if row.BaselineValid {
		out.Baselines++
	}
	// A missing event cannot contribute to either forecast-target intersection.
	if !row.EventValid {
		return false
	}
	out.Targets++
	// Preserve each forecast's separate overlap with the known target.
	if row.ModelValid {
		out.ModelTargets++
	}
	if row.BaselineValid {
		out.BaselineTargets++
	}
	// Only the full intersection participates in the scores and histograms.
	if !row.ModelValid || !row.BaselineValid {
		return false
	}
	out.Paired++
	return true
}

// finalize publishes one side's exact-bin evidence and scalar metrics into private output.
// Implementation: visit every bin in ascending order, publish occupied bins and
// sum absolute integer residuals; publish scalar ratios only for a nonempty cohort.
// Inputs: call-local context/workspace, one exact side, its detached report and paired count.
// Returns: nil or original context error; the caller discards partial output on failure.
// Determinism: bin order is fixed; all rounding is independent.
// Complexity: O(b) fixed-width work plus rational reductions/divisions, O(W) scratch.
// AI-Hints: ECE uses |S-H*D|, not Count*abs(Mean-Observed).
func (w *binaryWorkspace) finalize(ctx context.Context, a *sideAccumulator, report *Report, paired int) error {
	// Reset the reusable exact ECE numerator before processing the second side.
	w.calibration.SetInt64(0)
	for j := range a.bins {
		// Poll even for empty bins, including index zero in both histograms.
		if j%binPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Do not copy the populated bin accumulator by value.
		bin := &a.bins[j]
		// The zero-valued published bin already encodes an empty, undefined interval.
		if bin.count == 0 {
			continue
		}
		// Each occupied bin is defined even if all its outcomes are negative.
		report.Bins[j] = Bin{
			Count: bin.count, Events: bin.events, Defined: true,
			Mean:     w.rounded(&bin.sum, bin.count, probabilityShift),
			Observed: w.frequency(bin.events, bin.count),
		}
		// Convert the integer event count to grid units without float64 conversion.
		w.deviation.SetInt64(int64(bin.events))
		w.deviation.Lsh(&w.deviation, probabilityShift)
		// Accumulate the exact absolute residual for ECE before dividing by n.
		w.deviation.Sub(&bin.sum, &w.deviation)
		w.deviation.Abs(&w.deviation)
		w.calibration.Add(&w.calibration, &w.deviation)
	}
	// Empty cohorts retain the zero-value metrics and full empty bin arrays.
	if paired == 0 {
		return nil
	}
	// Publish independent exact ratios; none is derived from a rounded output field.
	report.Mean = w.rounded(&a.sum, paired, probabilityShift)
	report.Brier = w.rounded(&a.squares, paired, squaredShift)
	report.ECE = w.rounded(&w.calibration, paired, probabilityShift)
	return nil
}
