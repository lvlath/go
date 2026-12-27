// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore implements the common-mask scan and complete publication.
// This file owns coverage counters, independent histogram finalization and cancellation.
package forecastscore

import "context"

// scoreBinary executes the admitted two-sided scoring operation.
// It keeps the complete result private until all numerical work and cancellation checks finish.
//
// What:
//   - Allocate detached output, scan the three masks, accumulate paired rows, and publish both
//     reports.
//
// Why:
//   - Enforce one shared denominator while preserving the full original schedule and
//     independent availability counts.
//
// Implementation:
//   - Stage 1: Allocate Included and two independent public histograms plus final-size private
//     accumulators; initialize the call-local workspace.
//   - Stage 2: Poll row blocks, count masks without accessing absent payloads, and accumulate
//     both sides only for an included row.
//   - Stage 3: Finalize Model then Baseline, compute Observed and signed Gain when Paired is
//     positive, and poll immediately before returning.
//
// Behavior highlights:
//   - Empty inputs still produce non-nil Included and full independent bin arrays.
//   - Every cancellation discards all private output; no partial slices or shared scratch
//     escape.
//
// Inputs:
//   - ctx: usable admitted context; rows: stable read-only prevalidated slice; bins: admitted
//     count.
//
// Returns:
//   - Detached Result with exact counts and independently rounded metrics, or Result{} on
//     error.
//
// Errors:
//   - Original ctx.Err() at scan, either bin-finalization pass, or the final publication
//     checkpoint.
//
// Determinism:
//   - Original row indices, Model before Baseline, ascending bin index; exact sums make metrics
//     permutation-invariant.
//
// Complexity:
//   - Time O(n+b) at fixed widths; with W-bit operands and k pairs, O(n+k*M(W)+b*(W+R(W))).
//     Space O(n+b) published output and O(b*W) auxiliary bits.
//
// Notes:
//   - No row copy, no sorting, no global scratch and no retention. Stable read-only inputs can
//     be shared by independent calls.
//
// AI-Hints:
//   - Never publish before the final context check or compare the model and reference on
//     separate masks.
func scoreBinary(ctx context.Context, rows []BinaryRow, bins int) (Result, error) {
	// Allocate each output slice separately; make preserves non-nil empty Included.
	out := Result{
		Rows: len(rows), Included: make([]bool, len(rows)),
		Model: Report{Bins: make([]Bin, bins)}, Baseline: Report{Bins: make([]Bin, bins)},
	}
	// Allocate exact bins at final size before storing any wide integer.
	model := sideAccumulator{bins: make([]binAccumulator, bins)}
	// The reference must never share exact bin state with the candidate.
	baseline := sideAccumulator{bins: make([]binAccumulator, bins)}
	// Reuse one private scratch workspace across both sides and finalization.
	var work binaryWorkspace
	// Set the immutable grid and bin count once, before either side consumes rows.
	work.init(bins)
	// Scan the complete original schedule once; excluded positions remain false in Included.
	for i := range rows {
		// Poll before touching the next logical block of source rows.
		if i%rowPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err // Discard all private buffers on cancellation.
			}
		}
		// countRow consults only flags; numeric fields remain unread if unpaired.
		row := &rows[i]
		if !countRow(&out, row) {
			continue // Independent coverage was counted; no unavailable payload is read.
		}
		// Mark the full intersection at its original index and read the known event.
		out.Included[i] = true
		if row.Event {
			// Only positive events on the full intersection enter the common numerator.
			out.Events++
		}
		// Both sides see exactly the same event and cohort.
		work.add(&model, row.Model, row.Event)
		// Reuse scratch, not accumulators; the reference has its own probabilities/bins.
		work.add(&baseline, row.Baseline, row.Event)
	}
	// Even empty cohorts pass through both bin finalizations and cancellation polls.
	if err := work.finalize(ctx, &model, &out.Model, out.Paired); err != nil {
		return Result{}, err // Never publish a partially finalized model histogram.
	}
	// Finish the reference separately; even a completed model report remains private.
	if err := work.finalize(ctx, &baseline, &out.Baseline, out.Paired); err != nil {
		return Result{}, err // Atomic publication requires both complete reports.
	}
	// Guard every division; undefined values retain their positive-zero initialization.
	if out.Paired > 0 {
		out.Defined = true
		// Prevalence uses the exact shared positive-event count.
		out.Observed = work.frequency(out.Events, out.Paired)
		// Subtract exact squared sums before division or any binary64 publication.
		work.gain.Sub(&baseline.squares, &model.squares)
		// Divide the signed exact difference once and round independently of either Brier.
		out.Gain = work.rounded(&work.gain, out.Paired, squaredShift)
	}
	// No partially accumulated or rounded result can escape after observed cancellation.
	if err := ctx.Err(); err != nil {
		return Result{}, err // Even complete private metrics must be discarded here.
	}
	// Transfer only caller-owned slices and scalar values; no exact scratch escapes.
	return out, nil
}

// countRow updates independent availability and forecast-target intersection counts from flags only.
// Its return value is the sole paired admission decision for both reports.
//
// What:
//   - Apply the mask lattice without reading either numerical field or the event payload.
//
// Why:
//   - Separate availability failures from predictive accuracy and avoid treating unknown events
//     as negative outcomes.
//
// Implementation:
//   - Stage 1: Increment Models and Baselines independently.
//   - Stage 2: If EventValid is false, stop; otherwise increment Targets and each
//     forecast-target overlap.
//   - Stage 3: Require both forecasts, then increment Paired once and return true.
//
// Behavior highlights:
//   - All counters are bounded by the source slice length. An unpaired row can still increment
//     multiple coverage counters.
//
// Inputs:
//   - out: private result for this pass; row: stable row borrowed by address.
//
// Returns:
//   - true iff all three validity flags are true; mutates only coverage counters, not Included
//     or Events.
//
// Errors:
//   - None; admission and context polling occur in the enclosing scan.
//
// Determinism:
//   - Identical three flags produce identical counter increments regardless of payloads.
//
// Complexity:
//   - Time O(1), space O(1), no allocation.
//
// Notes:
//   - Only the enclosing scan marks Included and reads the known event.
//
// AI-Hints:
//   - EventValid gates target intersections, not the independent forecast counts. Do not gate
//     Models on BaselineValid.
func countRow(out *Result, row *BinaryRow) bool {
	// Count each forecast irrespective of the other two masks.
	if row.ModelValid {
		out.Models++ // Candidate availability does not depend on label or reference.
	}
	if row.BaselineValid {
		out.Baselines++ // Count reference availability independently.
	}
	// A missing event cannot contribute to either forecast-target intersection.
	if !row.EventValid {
		return false // Neither target intersection nor paired scoring is possible.
	}
	// A known negative outcome is just as available as a known positive outcome.
	out.Targets++
	// Preserve each forecast's separate overlap with the known target.
	if row.ModelValid {
		out.ModelTargets++ // Candidate/target intersection, regardless of reference.
	}
	if row.BaselineValid {
		out.BaselineTargets++ // Reference/target intersection, regardless of candidate.
	}
	// Only the full intersection participates in the scores and histograms.
	if !row.ModelValid || !row.BaselineValid {
		return false // Both reports must omit exactly the same row.
	}
	// All three flags are true, so increment the shared denominator once.
	out.Paired++
	return true // The scan may now access both probabilities and the event.
}

// finalize publishes one side's exact-bin evidence and scalar metrics into private output.
// It builds ECE from exact signed deviations before any division or rounded-bin arithmetic.
//
// What:
//   - Visit occupied intervals in ascending order and publish exact ratios for one report.
//
// Why:
//   - Preserve calibration discrepancies hidden by rounded bin means and prevent one side from
//     contaminating the other.
//
// Implementation:
//   - Stage 1: Reset the reusable ECE numerator and poll each bin block, including empty bins.
//   - Stage 2: For an occupied bin, publish Count/Events/Defined and independent ratios, then
//     add abs(S-H*D) to the exact ECE numerator.
//   - Stage 3: For a nonempty cohort publish Mean, Brier and ECE from independent exact ratios;
//     leave the empty report zero-initialized otherwise.
//
// Behavior highlights:
//   - Each histogram has its own membership and counts. Occupied bins without events are
//     defined.
//   - ECE takes the absolute value within each bin before summing; taking one global absolute
//     deviation would be a different statistic.
//
// Inputs:
//   - ctx: usable context; a: one exact side; report: private detached zero-initialized report
//     of matching shape; paired: shared nonnegative cohort size; w: private workspace.
//
// Returns:
//   - nil on complete finalization or the original context error; the enclosing call discards
//     output on error.
//
// Errors:
//   - ctx.Err() before indices 0,64,..., even if the bins are empty.
//
// Determinism:
//   - Ascending bin indices and independent nearest-even publications; no rounded intermediate
//     contributes to ECE.
//
// Complexity:
//   - Time O(b) at fixed width, O(b*(W+R(W))) in the variable-width model, O(W) reusable
//     scratch; public bins already allocated.
//
// Notes:
//   - The shared scratch must be reset between sides; sums and bins in a are borrowed, not
//     copied or modified.
//
// AI-Hints:
//   - Do not replace |S-H*D| with Count*abs(Mean-Observed); do not average fold ECE to obtain
//     pooled ECE.
func (w *binaryWorkspace) finalize(ctx context.Context, a *sideAccumulator, report *Report, paired int) error {
	// Reset the reusable exact ECE numerator before processing the second side.
	w.calibration.SetInt64(0)
	// Visit each interval in ascending order, including those with no common observations.
	for j := range a.bins {
		// Poll even for empty bins, including index zero in both histograms.
		if j%binPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err // The enclosing kernel discards both reports.
			}
		}
		// Do not copy the populated bin accumulator by value.
		bin := &a.bins[j]
		// The zero-valued published bin already encodes an empty, undefined interval.
		if bin.count == 0 {
			continue // Skip all division for empty intervals, not context polling.
		}
		// Each occupied bin is defined even if all its outcomes are negative.
		report.Bins[j] = Bin{
			Count: bin.count, Events: bin.events, Defined: true,
			Mean:     w.rounded(&bin.sum, bin.count, probabilityShift),
			Observed: w.frequency(bin.events, bin.count),
		}
		// Convert the integer event count to grid units without float64 conversion.
		w.deviation.SetInt64(int64(bin.events))
		// Scale H into the same probability units as the exact bin sum S.
		w.deviation.Lsh(&w.deviation, probabilityShift)
		// Accumulate the exact absolute residual for ECE before dividing by n.
		w.deviation.Sub(&bin.sum, &w.deviation)
		// Take the absolute value before summing across intervals; signs must not cancel.
		w.deviation.Abs(&w.deviation)
		// Add the unrounded deviation; a second side starts from a reset numerator.
		w.calibration.Add(&w.calibration, &w.deviation)
	}
	// Empty cohorts retain the zero-value metrics and full empty bin arrays.
	if paired == 0 {
		return nil // No divisive metric is mathematically defined for this cohort.
	}
	// Publish independent exact ratios; none is derived from a rounded output field.
	report.Mean = w.rounded(&a.sum, paired, probabilityShift)
	// Squared loss has twice the probability grid exponent.
	report.Brier = w.rounded(&a.squares, paired, squaredShift)
	// ECE divides the summed exact absolute grid deviations by the common count.
	report.ECE = w.rounded(&w.calibration, paired, probabilityShift)
	return nil // This private report is complete; publication is still the caller's job.
}
