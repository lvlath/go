// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore defines the original-index input and result artifacts.
// This file owns availability, definition, ownership and nilability contracts.
package forecastscore

// MaxBins caps the number of equal-width bins in each independent report.
// The inclusive bound limits the number of wide probability accumulators.
// Inputs: ScoreBinary admits an explicit count in [1, MaxBins] for each side.
// Errors: an out-of-range count returns ErrBins before payload inspection.
// Complexity: O(b) bin descriptors and O(b*W) exact accumulator bits for b bins.
// AI-Hints: choose a partition before evaluation; MaxBins is a resource ceiling,
// not a recommendation about statistical resolution.
const MaxBins = 1024

// BinaryRow carries two frozen predictions of one already aligned binary event.
// Each independent validity flag gates access to exactly one payload field.
// Implementation:
//   - Validate available Model and Baseline probabilities in that order.
//   - Count independent masks and their intersections.
//   - Accumulate scores only when all three flags are true.
//
// Behavior highlights: a zero BinaryRow has no available components.
// Inputs: finite probabilities in [0,1] when valid, binary outcome when valid.
// Returns: a reference-free value; ScoreBinary borrows the enclosing slice.
// Errors: ErrNaNInf and ErrProbability for available malformed probabilities.
// Determinism: validation and scoring follow original row indices.
// Complexity: O(1) storage and fixed-width per-row work.
// Notes: absent payloads may contain NaN or arbitrary placeholder values.
// AI-Hints: align event identity, horizon, version and issue provenance upstream.
// Never use Event=false to encode a missing outcome without clearing EventValid.
type BinaryRow struct {
	// Model is the candidate probability, in [0,1] when ModelValid is true.
	// It must describe the same event and horizon as Baseline.
	Model float64
	// Baseline is the explicitly supplied reference probability, in [0,1] when valid.
	// Supply a precommitted reference; no missing-value or historical-rate fallback exists.
	Baseline float64
	// Event is true for a positive outcome, false for an observed negative outcome.
	// It is ignored when EventValid is false.
	Event bool
	// ModelValid states whether Model is available, independently of other fields.
	// A false flag suppresses both validation and numerical access to Model.
	ModelValid bool
	// BaselineValid states whether Baseline is available, independently of other fields.
	// A false flag suppresses both validation and numerical access to Baseline.
	BaselineValid bool
	// EventValid states whether the target outcome is known and admitted upstream.
	// It does not suppress validation of an available forecast.
	EventValid bool
}

// Bin describes one equal-width probability interval on the common cohort.
// The final interval includes probability one; all other right edges are excluded.
// Implementation: count membership/events and sum probabilities exactly, then
// round mean and observed frequency independently for occupied intervals.
// Behavior highlights: Defined is equivalent to Count > 0 in a successful report.
// Inputs: the corresponding side's probabilities and shared valid outcomes.
// Returns: a detached value, with positive-zero metrics if empty.
// Errors: none directly; ScoreBinary owns admission and cancellation.
// Determinism: membership uses the exact represented binary64 value.
// Complexity: O(1) published storage; wide summation is private.
// Notes: Events <= Count; zero events does not imply an undefined bin.
// AI-Hints: do not reconstruct exact ECE from these rounded means.
type Bin struct {
	// Count counts common-cohort rows assigned to this interval.
	// Zero is equivalent to an undefined bin in a successful result.
	Count int
	// Events counts positive outcomes among those rows, not among all scheduled rows.
	// Its value lies between zero and Count inclusive.
	Events int
	// Mean is the independently rounded average predicted probability in this bin.
	// It is +0 for an empty bin and cannot recover the exact bin numerator.
	Mean float64
	// Observed is the independently rounded Events/Count, or +0 when empty.
	// A defined bin without events also has a genuine observed zero.
	Observed float64
	// Defined distinguishes an occupied interval from an empty interval.
	// Check it before interpreting Mean or Observed.
	Defined bool
}

// Report contains one side's common-cohort loss and calibration evidence.
// Mean, Brier and ECE are independent rounded projections of exact aggregates.
// Implementation: accumulate one probability sum, squared-error sum and bin
// histogram; publish means, Brier and ECE from their exact numerators.
// Behavior highlights: scalar metrics lie in [0,1]; zero cohort gives +0.
// Inputs: one side of the same Included mask and binary event outcomes.
// Returns: caller-owned Bins in increasing interval order.
// Errors: none directly; inspect the enclosing ScoreBinary error.
// Determinism: bin assignment is exact; no sorting or rounded intermediate mean.
// Complexity: O(b) published storage; fixed-width accumulation O(n+b).
// Notes: a shallow Report copy shares Bins, independent reports do not.
// AI-Hints: ECE is partition-dependent descriptive evidence, not a proper score.
type Report struct {
	// Mean is the average probability over the complete common cohort.
	// Compare with Result.Observed to inspect aggregate confidence bias.
	Mean float64
	// Brier is the average squared probability error over that cohort.
	// Lower is better; the exact loss is rounded independently of Gain.
	Brier float64
	// ECE is the sum of exact absolute bin residuals divided by cohort size.
	// Its value depends on the supplied bin partition, not just the probabilities.
	// It is not generally additive across folds, even with identical partitions.
	ECE float64
	// Bins contains exactly the requested number of intervals, including empty ones.
	// Its backing array belongs to the caller and is independent of the other report.
	Bins []Bin
}

// Result separates scheduled coverage, paired scoring and independent calibration.
// All metrics and both histograms refer to the same original-index intersection.
// Implementation:
//   - Count the independent and forecast-target masks without compacting rows.
//   - Accumulate both reports for the full intersection only.
//   - Publish detached slices and independently rounded scalars on success.
//
// Behavior highlights: Defined iff Paired > 0; Gain > 0 favors Model.
// Inputs: the aligned BinaryRow slice and explicit bin count passed to ScoreBinary.
// Returns: caller-owned non-nil Included and two distinct Bins slices on success.
// Errors: any failure returns Result{}; check error before consuming fields.
// Determinism: Included preserves original row indices; bins ascend by probability.
// Complexity: O(n+b) output storage and O(1) scalar metadata.
// Notes: copying Result by value copies slice headers, not backing arrays.
// AI-Hints: compare coverage before comparing gains across experiments; a zero
// rounded Gain need not imply equal exact losses. IsNil does not test Defined.
type Result struct {
	// Rows counts every scheduled input row, even when all components are missing.
	// It equals len(Included) on success and is the scheduled coverage denominator.
	Rows int
	// Models counts ModelValid independently of label or reference availability.
	// It bounds ModelTargets and Paired from above.
	Models int
	// Baselines counts BaselineValid independently of label or model availability.
	// It bounds BaselineTargets and Paired from above.
	Baselines int
	// Targets counts EventValid independently of either forecast.
	// It bounds both forecast-target counts from above.
	Targets int
	// ModelTargets counts ModelValid && EventValid, regardless of the reference.
	// It reveals candidate coverage loss relative to the known target population.
	ModelTargets int
	// BaselineTargets counts BaselineValid && EventValid, regardless of the model.
	// It reveals reference coverage loss relative to the known target population.
	BaselineTargets int
	// Paired counts the full intersection; it equals the number of true Included entries.
	// It is the sole denominator for both reports and Gain.
	Paired int
	// Events counts positive outcomes only within that intersection.
	// It never includes unpaired positive outcomes.
	Events int
	// Defined indicates whether divisive metrics are defined (Paired > 0).
	// It is not an error indicator or a measure of statistical sufficiency.
	Defined bool
	// Observed is the independently rounded Events/Paired, or +0 if undefined.
	// It describes test prevalence; it must not be used to fit the held-out baseline.
	Observed float64
	// Gain is the exact baseline-minus-model squared loss difference divided by Paired.
	// It is rounded once and never obtained by subtracting published Brier scores.
	Gain float64
	// Model describes the candidate on the common mask.
	// Its bin membership is independent of the reference partition occupancy.
	Model Report
	// Baseline describes the explicit reference on the same mask.
	// Its histogram never borrows the candidate histogram backing array.
	Baseline Report
	// Included marks every original input position; it is non-nil on empty success.
	// Preserve it with original row identifiers for cohort reconciliation.
	Included []bool
}

// IsNil reports receiver identity without dereferencing a possibly nil pointer.
// It implements structural nilability independently of result definition.
// Implementation: compare the receiver pointer to nil.
// Behavior highlights: a typed-nil pointer in an interface is recognized.
// Inputs: r, a possibly nil *Result.
// Returns: true only for nil; &Result{} is non-nil.
// Errors: none; nil receivers are supported.
// Determinism: depends only on receiver identity.
// Complexity: O(1) time and space, no allocations.
// Notes: no fields are read or modified.
// AI-Hints: check error and Defined separately from nilability.
func (r *Result) IsNil() bool {
	return r == nil
}

// Assert structural nilability without importing an unrelated graph domain.
var _ interface{ IsNil() bool } = (*Result)(nil)
