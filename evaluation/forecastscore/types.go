// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore defines the original-index input and result artifacts.
// This file owns availability, definition, ownership and nilability contracts.
package forecastscore

// MaxBins caps the number of equal-width intervals per report.
// The inclusive ceiling bounds wide per-bin storage independently of row count.
//
// What:
//   - Define the upper endpoint of the explicit histogram configuration domain.
//
// Why:
//   - Prevent accidental requests for an unbounded number of wide accumulators.
//
// Implementation:
//   - Stage 1: Check the bin count against [1, MaxBins].
//   - Stage 2: Reserve both public and private histograms at the admitted length.
//   - Stage 3: Finalize exactly that many intervals per side, including empty intervals.
//
// Behavior highlights:
//   - The ceiling does not impose a default or a statistically recommended resolution.
//
// Inputs:
//   - bins: explicit argument to ScoreBinary.
//
// Returns:
//   - Constant 1024; it bounds each report separately.
//
// Errors:
//   - ErrBins for a count outside [1, MaxBins].
//
// Determinism:
//   - Same inclusive limit on every supported architecture.
//
// Complexity:
//   - Time O(1) to check; O(b*W) private bits and O(b) public bin descriptors for b admitted
//     bins.
//
// Notes:
//   - Changing the ceiling changes resource admission and must preserve arithmetic
//     representability.
//
// AI-Hints:
//   - Predeclare bin resolution before evaluation; do not interpret a very sparse 1024-bin
//     report as reliable calibration evidence.
const MaxBins = 1024

// BinaryRow carries two frozen predictions of one already aligned binary event.
// Each independent validity flag gates access to exactly one payload field.
//
// What:
//   - Represent one scheduled observation before common-cohort selection.
//
// Why:
//   - Retain the source opportunity even if one or both forecasts or the outcome are
//     unavailable.
//
// Implementation:
//   - Stage 1: Validate available Model and Baseline in original row order.
//   - Stage 2: Count each flag and its target intersections independently.
//   - Stage 3: Include the event and both probabilities in numerical scores only when all flags
//     are true.
//
// Behavior highlights:
//   - Zero BinaryRow has no available components; valid probability zero and valid negative
//     event are real observations.
//
// Inputs:
//   - Model and Baseline: finite [0,1] probabilities when their flags are true; Event: known
//     Boolean outcome when EventValid is true.
//
// Returns:
//   - A reference-free record; ScoreBinary borrows the enclosing slice for the duration of the
//     call.
//
// Errors:
//   - ErrNaNInf or ErrProbability for malformed available probabilities, even on unpaired rows.
//
// Determinism:
//   - Original input indices are preserved; validity gates do not depend on probability
//     magnitudes.
//
// Complexity:
//   - Space O(1) per row; fixed-width mask and validation work O(1) per row.
//
// Notes:
//   - Absent payloads may contain NaN, infinity or arbitrary placeholders; the caller is
//     responsible for alignment, event version, horizon and maturity.
//
// AI-Hints:
//   - Never use Event=false to encode an unknown label without clearing EventValid. Do not make
//     an unavailable baseline valid merely to increase coverage.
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
// The last interval includes probability one; other right endpoints are excluded.
//
// What:
//   - Expose one side's occupancy, event count and reliability coordinates.
//
// Why:
//   - Distinguish the absence of evidence from genuine zero event frequency and diagnose
//     calibration by range.
//
// Implementation:
//   - Stage 1: Assign each available common-cohort probability using exact represented binary64
//     membership.
//   - Stage 2: Count members and events and accumulate their probability sum exactly.
//   - Stage 3: Publish independent mean and observed ratios for occupied bins; leave empty bins
//     zero-valued.
//
// Behavior highlights:
//   - Defined iff Count > 0 on success; 0 <= Events <= Count.
//
// Inputs:
//   - One report's probabilities, the shared known outcomes and an explicit partition.
//
// Returns:
//   - Detached value; an empty interval has Count=Events=0, Defined=false and positive-zero
//     Mean/Observed.
//
// Errors:
//   - None directly; ScoreBinary owns admission and cancellation.
//
// Determinism:
//   - Membership uses exact j/b boundaries; publication is ascending by interval index.
//
// Complexity:
//   - Published space O(1) per bin; wide accumulation and rounding are private.
//
// Notes:
//   - The reported mean is a rounded coordinate, not an exact sum; a defined bin with no events
//     has Observed=+0.
//
// AI-Hints:
//   - Never reconstruct exact ECE from these rounded coordinates or interpret empty bins as
//     perfectly calibrated.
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

// Report contains one side's common-cohort loss and reliability evidence.
// Mean, Brier and ECE are independent rounded projections of exact aggregates.
//
// What:
//   - Expose one frozen forecast's metrics and independent histogram on the shared Included
//     mask.
//
// Why:
//   - Separate squared scoring from calibration diagnostics rather than selecting a model by
//     ECE alone.
//
// Implementation:
//   - Stage 1: Accumulate the side probability sum, squared-error sum and its own bin
//     statistics.
//   - Stage 2: Publish occupied-bin means and frequencies independently and sum exact absolute
//     bin deviations.
//   - Stage 3: Publish Mean, Brier and ECE independently; leave all divisive fields zero if
//     there are no pairs.
//
// Behavior highlights:
//   - Scalar metrics are in [0,1]; Brier is independent of the bin resolution but ECE is not.
//
// Inputs:
//   - One side of the same full intersection and known binary outcomes.
//
// Returns:
//   - Caller-owned Bins in ascending interval order, exactly the requested count on success.
//
// Errors:
//   - None directly; inspect the enclosing ScoreBinary error before consuming a report.
//
// Determinism:
//   - Exact bin membership and nearest-even ratios; no sorting or rounded intermediate mean.
//
// Complexity:
//   - Published space O(b); fixed-width accumulation/finalization O(n+b) over n scheduled rows.
//
// Notes:
//   - A shallow Report copy shares its Bins; independently returned Model/Baseline reports do
//     not.
//
// AI-Hints:
//   - ECE is partition-dependent descriptive evidence, not a proper score. Preserve source rows
//     to replay pooled reports.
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
// All numerical metrics and both histograms refer to the same original-index intersection.
//
// What:
//   - Carry independent availability counts, both forecast-target intersections and the common
//     evaluation artifacts.
//
// Why:
//   - Allow an auditor to reconcile model comparison with missing forecasts and matured
//     outcomes before interpreting gain.
//
// Implementation:
//   - Stage 1: Count availability without compacting rows, and record the three-way
//     intersection in Included.
//   - Stage 2: Accumulate both reports on exactly that intersection, and form the exact signed
//     squared-sum difference.
//   - Stage 3: Publish detached slices and independently rounded scalar ratios only after
//     successful finalization.
//
// Behavior highlights:
//   - Defined iff Paired > 0; positive Gain favors Model. Counts satisfy Paired <= ModelTargets
//     <= min(Models, Targets) and the analogous baseline bounds.
//   - Each side has sum(Bin.Count)=Paired and sum(Bin.Events)=Events on success.
//
// Inputs:
//   - Aligned BinaryRow slice and explicit bin count passed to ScoreBinary.
//
// Returns:
//   - Caller-owned non-nil Included and two distinct Bins slices on success; scalar counts
//     describe original rows.
//
// Errors:
//   - Any ScoreBinary error returns Result{}, with nil slices and zero scalars; no partial
//     report.
//
// Determinism:
//   - Included preserves source indices; bins ascend by probability; exact aggregation is
//     permutation-invariant except for Included ordering.
//
// Complexity:
//   - Published space O(n+b), O(1) scalar metadata; private wide storage is not retained.
//
// Notes:
//   - Shallow copies share backing arrays with the original Result. A zero or undefined result
//     is not evidence of equality or successful scoring.
//
// Nilability:
//   - IsNil is a pointer-identity helper; check error first, then Defined for mathematical
//     interpretation.
//
// AI-Hints:
//   - Compare Included element by element across reports; equal Paired counts do not prove
//     equal cohorts.
//   - Do not subtract published Briers to reconstruct Gain or fit a baseline from Observed. A
//     rounded zero Gain does not prove equal exact sums.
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
	// Its range is [-1,1]; positive favors Model. It is rounded once, independently
	// of both published Brier scores; zero may also be an underflowed advantage.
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
// It implements structural nilability independently of the statistical definition of the result.
//
// What:
//   - Identify a nil *Result even when stored inside an interface.
//
// Why:
//   - Distinguish an absent object from a present but mathematically undefined report.
//
// Implementation:
//   - Stage 1: Accept the receiver without accessing fields.
//   - Stage 2: Compare the receiver pointer directly with nil.
//   - Stage 3: Return that Boolean without allocation or mutation.
//
// Behavior highlights:
//   - A typed-nil pointer is recognized; &Result{} is non-nil.
//
// Inputs:
//   - r: possibly nil *Result.
//
// Returns:
//   - true iff r == nil.
//
// Errors:
//   - None; nil receivers are supported.
//
// Determinism:
//   - Pure pointer check with no package state.
//
// Complexity:
//   - Time O(1), space O(1), no allocation.
//
// Notes:
//   - Does not classify errors or inspect Defined, Included or Bins.
//
// Nilability:
//   - Nil receiver is legal; no dereference takes place.
//
// AI-Hints:
//   - Use the nilable interface for optional pointers; for ScoreBinary always inspect error and
//     then Defined.
func (r *Result) IsNil() bool {
	// Compare identity without accessing fields, including on a typed-nil receiver.
	return r == nil
}

// Assert structural nilability without importing an unrelated graph domain.
var _ interface{ IsNil() bool } = (*Result)(nil)
