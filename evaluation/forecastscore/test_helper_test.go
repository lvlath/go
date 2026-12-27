// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test provides independent rational reference calculations.
// This file deliberately avoids binary64 decoding, scaled integer arithmetic and reflection.
//
// AI-Hints:
//   - maintain independence from the production decoder and distinguish nil from empty.
package forecastscore_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// fullRow constructs one fully available aligned binary forecast record.
// It does not infer availability from the numerical values or the outcome.
//
// What:
//   - Create a reference-free fixture with all three flags true.
//
// Why:
//   - Keep numeric zero and a known false outcome distinct from missing components.
//
// Implementation:
//   - Stage 1: Accept two probability payloads and a Boolean outcome.
//   - Stage 2: Assign every payload to its own field and set all validity flags.
//   - Stage 3: Return the value without normalization or validation.
//
// Behavior highlights:
//   - Malformed values are intentionally allowed when a guard test needs them.
//
// Inputs:
//   - model and baseline: raw test payloads; event: the known Boolean label.
//
// Returns:
//   - One BinaryRow with all three masks true.
//
// Errors:
//   - None; the public facade under test is responsible for validation.
//
// Determinism:
//   - Pure field construction.
//
// Complexity:
//   - Time O(1), space O(1).
//
// Notes:
//   - For masked fixtures explicitly override the corresponding validity flag.
//
// AI-Hints:
//   - Never turn a zero or false payload into an unavailable observation.
func fullRow(model, baseline float64, event bool) forecastscore.BinaryRow {
	return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
		ModelValid: true, BaselineValid: true, EventValid: true}
}

// goldenRows creates the hand-derived nine-row score and coverage witness.
// Its first four rows are common pairs; five additional rows exercise independent availability.
//
// What:
//   - Prepare the canonical mixed-mask fixture with hidden invalid placeholders.
//
// Why:
//   - Detect accidental use of an independent or target-only denominator instead of the common
//     cohort.
//
// Implementation:
//   - Stage 1: Create four legal fully available observations.
//   - Stage 2: Append rows with masks 101, 011, 110, 001 and 000 in Model/Baseline/Event order.
//   - Stage 3: Return fresh storage for independent test mutations.
//
// Behavior highlights:
//   - Expected counts are Rows=9, Models=6, Baselines=6, Targets=7 and Paired=4.
//
// Inputs:
//   - None; fixed mathematical data.
//
// Returns:
//   - A new mutable nine-row slice, owned by the caller.
//
// Errors:
//   - None; all available fields satisfy the probability domain.
//
// Determinism:
//   - The row order and all hidden values are fixed.
//
// Complexity:
//   - Time O(1), space O(1) for the fixed fixture.
//
// Notes:
//   - Do not compact these rows before passing them to ScoreBinary.
//
// AI-Hints:
//   - The fixture includes available forecasts outside the common cohort; preserve those flags
//     when checking coverage.
func goldenRows() []forecastscore.BinaryRow {
	return []forecastscore.BinaryRow{
		fullRow(0, .5, false), fullRow(.5, .5, true), fullRow(.5, .5, false), fullRow(1, .5, true),
		{Model: .9, ModelValid: true, Baseline: math.NaN(), EventValid: true},
		{Model: math.Inf(1), Baseline: .1, BaselineValid: true, EventValid: true, Event: true},
		{Model: .25, Baseline: .75, ModelValid: true, BaselineValid: true},
		{Model: -9, Baseline: 9, EventValid: true, Event: true},
		{Model: math.NaN(), Baseline: math.NaN()},
	}
}

// referenceSide stores exact rational sums and independent reliability occupancy.
// It intentionally uses no production grid constants or bit decoder.
//
// What:
//   - Maintain exact rational probabilities, squares and rational interval boundaries.
//
// Why:
//   - Provide a separately derived reference that detects defects in integer grid decoding and
//     binning.
//
// Implementation:
//   - Stage 1: Allocate the fixed-length slices and exact rational edges.
//   - Stage 2: Add each admitted probability and its signed squared residual using Rat.
//   - Stage 3: Borrow exact sums for independent publication.
//
// Behavior highlights:
//   - Membership is found by sequential comparisons, not scaled integer indexing.
//
// Inputs:
//   - Finite admitted probabilities and known events.
//
// Returns:
//   - Private oracle state, with no shared buffers between sides.
//
// Errors:
//   - None under the reference preconditions; validation has separate tests.
//
// Determinism:
//   - Exact rational arithmetic and ascending edge comparisons.
//
// Complexity:
//   - Time O(b) edge comparisons per row; O(b) retained rationals at bounded input width.
//
// Notes:
//   - Filled Rat values are addressed through pointers and not copied by value.
//
// AI-Hints:
//   - Do not replace rational edge comparisons with int(float64(b)*p) or production helper
//     calls.
type referenceSide struct {
	sum, squared   big.Rat
	bins           []big.Rat
	boundaries     []big.Rat
	counts, events []int
}

// newReferenceSide constructs the independently represented reliability partition.
// Every interior edge is an exact fraction j/b and is stored before scanning rows.
//
// What:
//   - Initialize zero-ready rational sums and exact interior edges.
//
// Why:
//   - Use a representation independent of production integer products and shifts.
//
// Implementation:
//   - Stage 1: Allocate fixed-length bins, boundaries and counters.
//   - Stage 2: Visit the b-1 interior edges and assign j/b using SetFrac64.
//   - Stage 3: Return the uniquely owned side state.
//
// Behavior highlights:
//   - One bin has no interior edges; p=1 is handled by the final interval.
//
// Inputs:
//   - bins: admitted positive interval count.
//
// Returns:
//   - A private referenceSide pointer with zero totals and exact edges.
//
// Errors:
//   - None for admitted bins.
//
// Determinism:
//   - Edges strictly ascend in rational order.
//
// Complexity:
//   - Time O(b), space O(b) rational descriptors and edge operands at fixed width.
//
// Notes:
//   - Allocate before any Rat is populated; do not shallow-copy the returned state.
//
// AI-Hints:
//   - Do not derive rational edges by converting rounded float64(j)/float64(b).
func newReferenceSide(bins int) *referenceSide {
	// Precompute exact rational edges once; the oracle still searches them sequentially.
	s := &referenceSide{bins: make([]big.Rat, bins), boundaries: make([]big.Rat, bins-1),
		counts: make([]int, bins), events: make([]int, bins)}
	for j := range s.boundaries {
		s.boundaries[j].SetFrac64(int64(j+1), int64(bins))
	}
	return s
}

// addReference accumulates an admitted probability using exact rational arithmetic.
// Sequential rational boundary comparisons intentionally differ from the production index calculation.
//
// What:
//   - Compute rational probability sums, signed squared residuals and occupancy for one side.
//
// Why:
//   - Detect grid-shift, endpoint, square and bin membership errors with an independent method.
//
// Implementation:
//   - Stage 1: Convert p with SetFloat64 and add the exact rational to the total.
//   - Stage 2: Subtract the integer outcome and square the signed residual.
//   - Stage 3: Find the first strictly greater interior edge and update its bin counts/sum.
//
// Behavior highlights:
//   - Equality with an interior edge moves to the right; the last bin includes one.
//
// Inputs:
//   - s: initialized private reference side; p: admitted binary64; event: known Boolean label.
//
// Returns:
//   - Mutated exact reference totals and one bin; no rounded metric.
//
// Errors:
//   - None under the admitted domain; nonfinite payloads are not passed here.
//
// Determinism:
//   - Exact rational additions and ascending boundary comparisons.
//
// Complexity:
//   - Time O(b) rational comparisons plus rational arithmetic per row; O(W) temporary bits at
//     bounded operand width.
//
// Notes:
//   - Reference runtime is intentionally slower than production; no shared implementation
//     helpers.
//
// AI-Hints:
//   - Keep the signed rational residual and linear edge search independent of the production
//     representation.
func (s *referenceSide) addReference(p float64, event bool) {
	// SetFloat64 recovers the exact rational value without a bit-level decoder.
	q := new(big.Rat).SetFloat64(p)
	s.sum.Add(&s.sum, q)
	// Use the signed residual and its rational square, not a grid-scaled integer.
	delta := new(big.Rat).Set(q)
	if event {
		delta.Sub(delta, big.NewRat(1, 1))
	}
	s.squared.Add(&s.squared, delta.Mul(delta, delta))
	// Locate the first strictly greater rational right boundary; equality moves right.
	j := 0
	for j < len(s.boundaries) && q.Cmp(&s.boundaries[j]) >= 0 {
		j++
	}
	s.bins[j].Add(&s.bins[j], q)
	s.counts[j]++
	if event {
		s.events[j]++
	}
}

// ratFloat publishes an independently constructed rational as binary64.
// It shares the standard rounding primitive, not the production numerator construction.
//
// What:
//   - Round the reference value once and canonicalize both zero signs.
//
// Why:
//   - Compare output bits, including underflow and ties, rather than tolerances.
//
// Implementation:
//   - Stage 1: Accept an exact rational.
//   - Stage 2: Convert once with Rat.Float64.
//   - Stage 3: Normalize zero and return every nonzero value unchanged.
//
// Behavior highlights:
//   - A negative rational may round to +0 after canonicalization.
//
// Inputs:
//   - q: non-nil exact rational, bounded by one in the reference score domain.
//
// Returns:
//   - One binary64 reference value.
//
// Errors:
//   - None under the reference preconditions.
//
// Determinism:
//   - Nearest-even conversion depends only on q.
//
// Complexity:
//   - Time includes rational conversion; bounded-width reference use, O(W) scratch.
//
// Notes:
//   - The oracle relies on Go math/big rounding, so hand-derived tie tests also protect
//     publication.
//
// AI-Hints:
//   - Do not use an epsilon comparison for reference values or preserve negative underflow
//     zero.
func ratFloat(q *big.Rat) float64 {
	v, _ := q.Float64()
	if v == 0 {
		return 0
	}
	return v
}

// ratMean divides an exact rational numerator by a positive integer count.
// It preserves the input numerator for later independent reference checks.
//
// What:
//   - Construct an exact average and publish through ratFloat.
//
// Why:
//   - Avoid mutating a reference sum while computing several statistics from it.
//
// Implementation:
//   - Stage 1: Require positive n.
//   - Stage 2: Build a new rational denominator n and divide into a fresh receiver.
//   - Stage 3: Round the quotient once through ratFloat.
//
// Behavior highlights:
//   - The original numerator is read-only.
//
// Inputs:
//   - q: non-nil rational numerator; n: positive count.
//
// Returns:
//   - Correctly rounded reference ratio with canonical zero.
//
// Errors:
//   - None under the positive-denominator invariant.
//
// Determinism:
//   - Exact rational division then nearest-even conversion.
//
// Complexity:
//   - Time includes rational reduction and conversion; O(W) temporary storage.
//
// Notes:
//   - Do not invoke for an empty cohort.
//
// AI-Hints:
//   - Divide the exact rational before any float64 conversion.
func ratMean(q *big.Rat, n int) float64 {
	return ratFloat(new(big.Rat).Quo(q, big.NewRat(int64(n), 1)))
}

// referenceReport builds one side's independent public reference report.
// It calculates ECE from exact rational bin sums and event counts.
//
// What:
//   - Publish exact Mean, Brier, bin means/frequencies and ECE for a shared cohort.
//
// Why:
//   - Provide a whole-report comparison that catches rounded ECE and omitted empty-bin errors.
//
// Implementation:
//   - Stage 1: Allocate exactly the requested bin shape; retain zero values if paired is zero.
//   - Stage 2: For occupied bins publish independent ratios and sum exact absolute rational
//     deviations.
//   - Stage 3: Divide the accumulated ECE numerator by the paired count once.
//
// Behavior highlights:
//   - Empty bins are retained; positive count with zero events is defined.
//
// Inputs:
//   - s: complete reference side; paired: shared nonnegative denominator.
//
// Returns:
//   - Detached expected Report with independently rounded fields.
//
// Errors:
//   - None for internally consistent reference state.
//
// Determinism:
//   - Ascending bin order and exact rational arithmetic.
//
// Complexity:
//   - Time O(b) rational operations; space O(b) published bins and bounded scratch.
//
// Notes:
//   - Do not modify the reference totals while publishing.
//
// AI-Hints:
//   - Do not reuse production finalization or derive ECE from published Bin.Mean and Observed.
func referenceReport(s *referenceSide, paired int) forecastscore.Report {
	out := forecastscore.Report{Bins: make([]forecastscore.Bin, len(s.bins))}
	if paired == 0 {
		return out
	}
	out.Mean = ratMean(&s.sum, paired)
	out.Brier = ratMean(&s.squared, paired)
	var ece big.Rat
	for j, count := range s.counts {
		if count == 0 {
			continue
		}
		h := s.events[j]
		out.Bins[j] = forecastscore.Bin{Count: count, Events: h, Defined: true,
			Mean: ratMean(&s.bins[j], count), Observed: ratFloat(big.NewRat(int64(h), int64(count)))}
		d := new(big.Rat).Sub(&s.bins[j], big.NewRat(int64(h), 1))
		ece.Add(&ece, d.Abs(d))
	}
	out.ECE = ratMean(&ece, paired)
	return out
}

// oracle computes all public score and coverage fields for prevalidated rows.
// Its rational implementation and mask expressions are independent of production helpers.
//
// What:
//   - Construct the reference Result on the exact three-way intersection.
//
// Why:
//   - Detect wrong mask counts, missing intervals, denominator drift and numerical rounding
//     defects together.
//
// Implementation:
//   - Stage 1: Allocate the original-index mask and two independent rational sides.
//   - Stage 2: Count each validity predicate directly; accumulate values only on the full
//     intersection.
//   - Stage 3: Publish both reports, prevalence and the signed exact squared-loss difference.
//
// Behavior highlights:
//   - Nil/empty shape and all published field bits are compared by the owning test.
//
// Inputs:
//   - rows: prevalidated fixture, borrowed read-only; bins: admitted interval count.
//
// Returns:
//   - Independent complete expected Result.
//
// Errors:
//   - None under reference preconditions; invalid-input rejection is tested separately.
//
// Determinism:
//   - Exact rational sums and original-index mask; edges scanned in ascending order.
//
// Complexity:
//   - Time O(n+b+k*b) at bounded widths, including edge preparation and k paired rows; space O(n+b) published
//     descriptors and O(b) exact rationals.
//
// Notes:
//   - Does not implement context or resource admission; those are tested against ScoreBinary
//     itself.
//
// AI-Hints:
//   - Never import unexported production helpers to calculate an expected numerical answer.
func oracle(rows []forecastscore.BinaryRow, bins int) forecastscore.Result {
	out := forecastscore.Result{Rows: len(rows), Included: make([]bool, len(rows))}
	model, base := newReferenceSide(bins), newReferenceSide(bins)
	for i := range rows {
		r := &rows[i]
		if r.ModelValid {
			out.Models++
		}
		if r.BaselineValid {
			out.Baselines++
		}
		if r.EventValid {
			out.Targets++
		}
		if r.ModelValid && r.EventValid {
			out.ModelTargets++
		}
		if r.BaselineValid && r.EventValid {
			out.BaselineTargets++
		}
		out.Included[i] = r.ModelValid && r.BaselineValid && r.EventValid
		if out.Included[i] {
			out.Paired++
			if r.Event {
				out.Events++
			}
			model.addReference(r.Model, r.Event)
			base.addReference(r.Baseline, r.Event)
		}
	}
	out.Defined = out.Paired != 0
	out.Model, out.Baseline = referenceReport(model, out.Paired), referenceReport(base, out.Paired)
	if out.Defined {
		out.Observed = ratFloat(big.NewRat(int64(out.Events), int64(out.Paired)))
		out.Gain = ratMean(new(big.Rat).Sub(&base.squared, &model.squared), out.Paired)
	}
	return out
}

// mustErrorIs asserts sentinel classification using the standard error protocol.
// It does not use diagnostic text to determine the error category.
//
// What:
//   - Check that the returned error wraps the expected sentinel.
//
// Why:
//   - Preserve errors.Is compatibility even if diagnostic details evolve.
//
// Implementation:
//   - Stage 1: Mark the calling test location as the diagnostic origin.
//   - Stage 2: Classify the error with errors.Is.
//   - Stage 3: Fail the owning test if the expected category is absent.
//
// Behavior highlights:
//   - Both direct sentinel and wrapped errors are accepted.
//
// Inputs:
//   - t: owning testing.T; got and want: observed error and expected sentinel.
//
// Returns:
//   - No value; fails the test on mismatch.
//
// Errors:
//   - A failed assertion is a test failure, not a production error.
//
// Determinism:
//   - Uses the standard error chain and fixed diagnostic format.
//
// Complexity:
//   - Time O(chain length), space O(1) for the usual wrapped sentinel chain.
//
// Notes:
//   - Diagnostic text can be tested separately as a human-facing coordinate check.
//
// AI-Hints:
//   - Do not replace errors.Is with string matching.
func mustErrorIs(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error=%v want errors.Is(...,%v)", got, want)
	}
}

// mustEqualFloat compares represented binary64 values bit for bit.
// It distinguishes positive and negative zero and exposes subnormal discrepancies.
//
// What:
//   - Assert the exact publication law, not an approximate numeric distance.
//
// Why:
//   - Protect small gains and calibration deviations that tolerances would hide.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare Float64bits of the actual and expected values.
//   - Stage 3: Report decimal and hexadecimal representations on mismatch.
//
// Behavior highlights:
//   - An underflowed positive zero is distinct from negative zero.
//
// Inputs:
//   - t: owning test; got and want: represented scores; field: diagnostic coordinate.
//
// Returns:
//   - No value; fails the owning test on any bit mismatch.
//
// Errors:
//   - Mismatch terminates the test via Fatalf.
//
// Determinism:
//   - Exact bit comparison with no tolerance.
//
// Complexity:
//   - Time O(1), space O(1), excluding diagnostic allocation on failure.
//
// Notes:
//   - Expected values should be independently derived from the mathematical contract.
//
// AI-Hints:
//   - Do not weaken exact-output tests to approximate float comparisons.
func mustEqualFloat(t *testing.T, got, want float64, field string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %.17g (%016x), want %.17g (%016x)", field, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// mustEqualReport verifies one complete published report against an expected report.
// Shape, occupancy, definition and binary64 bits are all part of the result contract.
//
// What:
//   - Compare the overall fields and every ordered bin.
//
// Why:
//   - Detect missing empty intervals, incorrect counts and rounded-metric errors
//     simultaneously.
//
// Implementation:
//   - Stage 1: Compare scalar metric bits.
//   - Stage 2: Check bin length and nil state before indexing.
//   - Stage 3: Compare every bin count, event count, definition flag and numerical coordinate.
//
// Behavior highlights:
//   - A nil histogram differs from a non-nil empty histogram.
//
// Inputs:
//   - t: owning test; got and want: public report values borrowed read-only; field: diagnostic side name.
//
// Returns:
//   - No value; fail on the first differing field.
//
// Errors:
//   - A mismatch terminates the test with coordinates.
//
// Determinism:
//   - Ascending bin order; exact bit equality for all floats.
//
// Complexity:
//   - Time O(b), space O(1) auxiliary outside diagnostics.
//
// Notes:
//   - Report values may share their own slices; this helper does not mutate either operand.
//
// AI-Hints:
//   - Do not use reflect.DeepEqual or omit Defined/empty bins from reference comparison.
func mustEqualReport(t *testing.T, got, want forecastscore.Report, field string) {
	// Attribute a failure to the calling contract test rather than this helper.
	t.Helper()
	// Compare independently rounded scalars, preserving the report identity in diagnostics.
	mustEqualFloat(t, got.Mean, want.Mean, field+".Mean")
	mustEqualFloat(t, got.Brier, want.Brier, field+".Brier")
	mustEqualFloat(t, got.ECE, want.ECE, field+".ECE")
	// Nil and empty histograms are different shapes; check before indexing.
	mustNilState(t, got.Bins, want.Bins == nil, field+".Bins")
	mustEqualInt(t, len(got.Bins), len(want.Bins), field+".Bins length")
	for j, g := range got.Bins {
		// Bin values have no slice or wide-integer storage; value copies are safe here.
		w := want.Bins[j]
		// Report all occupancy/definition fields together on mismatch.
		if g.Count != w.Count || g.Events != w.Events || g.Defined != w.Defined {
			t.Fatalf("%s.Bins[%d]: got %+v, want %+v", field, j, g, w)
		}
		// Format the indexed coordinate only on failure to avoid per-bin diagnostic allocation.
		if math.Float64bits(g.Mean) != math.Float64bits(w.Mean) {
			mustEqualFloat(t, g.Mean, w.Mean, fmt.Sprintf("%s.Bins[%d].Mean", field, j))
		}
		if math.Float64bits(g.Observed) != math.Float64bits(w.Observed) {
			mustEqualFloat(t, g.Observed, w.Observed, fmt.Sprintf("%s.Bins[%d].Observed", field, j))
		}
	}
}

// mustEqualResult verifies every published field of the complete result.
// Independent coverage and original-index shape are checked alongside exact numerical output.
//
// What:
//   - Compare counters, definition, prevalence, gain, both reports and Included.
//
// Why:
//   - Reject partial results on error and distinguish successful empty output from Result{}.
//
// Implementation:
//   - Stage 1: Compare all eight counters and Defined.
//   - Stage 2: Compare Observed/Gain bits and both complete reports.
//   - Stage 3: Check Included nil state and length, then compare each original position.
//
// Behavior highlights:
//   - A value comparison alone is insufficient for slice ownership; mutation tests cover that
//     separately.
//
// Inputs:
//   - t: owning test; got and want: public Result values.
//
// Returns:
//   - No value; fails on the first discrepancy.
//
// Errors:
//   - A failed equality check terminates the test.
//
// Determinism:
//   - Fixed field order and ascending source/bin indices.
//
// Complexity:
//   - Time O(n+b), space O(1) auxiliary outside diagnostic allocation.
//
// Notes:
//   - Does not modify or clone the reports.
//
// AI-Hints:
//   - Never compare only the two Brier values; the mask, Gain and ECE may expose distinct
//     defects.
func mustEqualResult(t *testing.T, got, want forecastscore.Result) {
	// Make the original assertion site visible in test failure output.
	t.Helper()
	// Compare all independent and intersected counts by name, not as anonymous positions.
	mustEqualInt(t, got.Rows, want.Rows, "Rows")
	mustEqualInt(t, got.Models, want.Models, "Models")
	mustEqualInt(t, got.Baselines, want.Baselines, "Baselines")
	mustEqualInt(t, got.Targets, want.Targets, "Targets")
	mustEqualInt(t, got.ModelTargets, want.ModelTargets, "ModelTargets")
	mustEqualInt(t, got.BaselineTargets, want.BaselineTargets, "BaselineTargets")
	mustEqualInt(t, got.Paired, want.Paired, "Paired")
	mustEqualInt(t, got.Events, want.Events, "Events")
	// Definition is independent of the numerical zero values.
	mustEqualBool(t, got.Defined, want.Defined, "Defined")
	// Compare the independently rounded shared ratios before comparing either side.
	mustEqualFloat(t, got.Observed, want.Observed, "Observed")
	mustEqualFloat(t, got.Gain, want.Gain, "Gain")
	// Report-specific coordinates distinguish candidate failures from reference failures.
	mustEqualReport(t, got.Model, want.Model, "Model")
	mustEqualReport(t, got.Baseline, want.Baseline, "Baseline")
	// Undefined success must retain a non-nil original-index mask; errors return nil.
	mustNilState(t, got.Included, want.Included == nil, "Included")
	mustEqualInt(t, len(got.Included), len(want.Included), "Included length")
	for i, included := range got.Included {
		// Preserve the original schedule coordinate in any mask discrepancy.
		if included != want.Included[i] {
			t.Fatalf("Included[%d]=%t want %t", i, included, want.Included[i])
		}
	}
}

// mustScore invokes the canonical public facade on a valid test fixture.
// Unexpected errors terminate the owning test before any result fields are consumed.
//
// What:
//   - Reduce repeated successful-call setup in numerical tests.
//
// Why:
//   - Ensure the test path always exercises public admission and the canonical kernel.
//
// Implementation:
//   - Stage 1: Mark the helper frame and construct a usable background context.
//   - Stage 2: Call forecastscore.ScoreBinary with the supplied rows and bins.
//   - Stage 3: Fail on error or return the detached successful Result.
//
// Behavior highlights:
//   - No alternative arithmetic or hidden default bin count is introduced.
//
// Inputs:
//   - t: owning test; rows: admitted fixture; bins: explicit requested resolution.
//
// Returns:
//   - Successful public Result.
//
// Errors:
//   - Unexpected errors fail the test; guard tests call the facade directly.
//
// Determinism:
//   - Uses the public operation's validation and accumulation order.
//
// Complexity:
//   - Time and space are those of ScoreBinary, including its output allocation.
//
// Notes:
//   - The helper never edits the fixture.
//
// AI-Hints:
//   - Use direct ScoreBinary calls for error and cancellation tests.
func mustScore(t *testing.T, rows []forecastscore.BinaryRow, bins int) forecastscore.Result {
	t.Helper()
	result, err := forecastscore.ScoreBinary(context.Background(), rows, bins)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

// pollContext cancels a real parent context at a deterministic Err checkpoint.
// A single synchronous call owns the logical counter; wall-clock scheduling is irrelevant.
//
// What:
//   - Wrap a context and count calls to Err.
//
// Why:
//   - Exercise cancellation at precise validation, scan, finalization and publication
//     boundaries.
//
// Implementation:
//   - Stage 1: Embed a real parent and store its cancel function plus a target ordinal.
//   - Stage 2: Advance the counter on each Err call; cancel the parent at the selected ordinal.
//   - Stage 3: Return the parent Err unchanged.
//
// Behavior highlights:
//   - The wrapper preserves context error identity; no sleep or real-time deadline race is
//     involved.
//
// Inputs:
//   - Context: active cancelable parent; cancel: its cancellation function; at: positive
//     logical ordinal.
//
// Returns:
//   - A test-owned context implementation.
//
// Errors:
//   - Returns the underlying context error once canceled.
//
// Determinism:
//   - The first cancellation is tied to the exact logical poll count.
//
// Complexity:
//   - Time O(1), space O(1) per poll.
//
// Notes:
//   - Not safe for simultaneous Err calls; used only by one synchronous scoring invocation.
//
// AI-Hints:
//   - Do not share the counter across parallel scoring calls or replace it with flaky timers.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

// Err advances the logical checkpoint and cancels at the configured ordinal.
// It reports the real parent context error without replacing its sentinel.
//
// What:
//   - Provide deterministic cancellation during a single scoring invocation.
//
// Why:
//   - Make test failures identify the exact polling boundary rather than wall-clock timing.
//
// Implementation:
//   - Stage 1: Increment the call-local checkpoint counter.
//   - Stage 2: Cancel the embedded parent exactly at the selected count.
//   - Stage 3: Return the parent's Err result.
//
// Behavior highlights:
//   - The parent is already canceled on and after the selected call.
//
// Inputs:
//   - p: private non-nil pollContext with its matching parent cancel function.
//
// Returns:
//   - nil while active or the unchanged parent error.
//
// Errors:
//   - context.Canceled from the real parent; any pre-existing parent error is preserved.
//
// Determinism:
//   - Monotonically increasing logical call ordinal.
//
// Complexity:
//   - Time O(1), space O(1) per call.
//
// Notes:
//   - Used only in a single synchronous scoring call; no lock or shared worker state.
//
// AI-Hints:
//   - Do not introduce sleeps or time-sensitive assumptions into cancellation tests.
func (p *pollContext) Err() error {
	p.calls++
	if p.calls == p.at {
		p.cancel()
	}
	return p.Context.Err()
}

// isNilLike recognizes nil states of the result and slice types used by this suite.
// Typed-nil Result pointers are classified through the public nilability contract.
//
// What:
//   - distinguish nil and non-nil empty artifacts without reflection.
//
// Why:
//   - Result{} on error must differ from the valid empty output shape.
//
// Implementation:
//   - Stage 1: Classify the supplied interface by its supported domain type.
//   - Stage 2: Compare slices directly or invoke the nilable method.
//   - Stage 3: Treat other concrete values as non-nil.
//
// Behavior highlights:
//   - a non-nil empty []bool or []Bin is not nil.
//
// Inputs:
//   - a Result nilable pointer/interface, an output slice, nil, or another concrete value.
//
// Returns:
//   - true for supported nil-like values only.
//
// Errors:
//   - none; use only with the suite's safe nilable implementations.
//
// Determinism:
//   - depends on type and identity, not field content.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - this helper is deliberately scoped, not a generic typed-nil detector.
//
// AI-Hints:
//   - never add reflect-based nil checks to exercise this package.
func isNilLike(value any) bool {
	// Inspect only the domain types whose nil states are part of the result law.
	switch v := value.(type) {
	case nil:
		return true // An absent interface carries no dynamic value.
	case interface{ IsNil() bool }:
		return v.IsNil() // The public nilable method handles typed-nil Result receivers.
	case []bool:
		return v == nil // A successful empty Included is deliberately non-nil.
	case []forecastscore.Bin:
		return v == nil // Distinguish failure from any allocated histogram.
	default:
		return false // Ordinary domain values have no nil state in this helper.
	}
}

// mustNilState compares the expected nil state of one supported domain artifact.
// It keeps successful empty slices distinct from absent error artifacts.
//
// Implementation:
//   - Stage 1: Mark the caller's assertion site.
//   - Stage 2: Classify through isNilLike.
//   - Stage 3: Fail with the field coordinate on mismatch.
//
// Behavior highlights:
//   - a typed-nil Result receiver is safe to inspect.
//
// Inputs:
//   - owning test, supported value, expected nil state and field name.
//
// Returns:
//   - no value; fails the test on mismatch.
//
// Errors:
//   - assertion failure only.
//
// Determinism:
//   - exact identity/shape check.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - does not interpret Defined or error status.
//
// AI-Hints:
//   - use this independently of scalar-value comparisons.
func mustNilState(t *testing.T, value any, wantNil bool, field string) {
	t.Helper() // Report the owning assertion rather than the helper internals.
	mustEqualBool(t, isNilLike(value), wantNil, field+" nil state")
}

// mustEqualBool checks an exact Boolean contract field with a named diagnostic.
// It is used for availability, definition and nil-state comparisons.
//
// Implementation: mark the helper, compare the flags, fail on mismatch.
//
// Behavior highlights:
//   - no truthiness conversion or defaulting.
//
// Inputs:
//   - owning test, observed/expected booleans and diagnostic coordinate.
//
// Returns:
//   - no value; a mismatch terminates the test.
//
// Errors:
//   - assertion failure only.
//
// Determinism:
//   - exact Boolean equality.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - the caller supplies the independent expected flag.
//
// AI-Hints:
//   - do not derive Defined from a rounded numerical zero.
func mustEqualBool(t *testing.T, got, want bool, field string) {
	t.Helper() // Keep failure attribution at the calling test.
	if got != want {
		t.Fatalf("%s: got %t want %t", field, got, want)
	}
}

// mustEqualInt checks one integer count or shape against its exact expected value.
// Named coordinates distinguish coverage numerators and denominators in failures.
//
// Implementation: mark the helper, compare exact integers, fail on mismatch.
//
// Behavior highlights:
//   - no float64 conversion or tolerance.
//
// Inputs:
//   - owning test, observed/expected ints and diagnostic coordinate.
//
// Returns:
//   - no value; a mismatch terminates the test.
//
// Errors:
//   - assertion failure only.
//
// Determinism:
//   - exact integer equality.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - handles both independent counts and shape lengths.
//
// AI-Hints:
//   - compare counts directly before interpreting rounded ratios.
func mustEqualInt(t *testing.T, got, want int, field string) {
	t.Helper() // Attribute the assertion to the owning contract test.
	if got != want {
		t.Fatalf("%s: got %d want %d", field, got, want)
	}
}

// mustEqualString checks human-facing diagnostic text after sentinel classification.
// Error identity remains the responsibility of mustErrorIs.
//
// Implementation: mark the helper, compare text exactly, fail on mismatch.
//
// Behavior highlights:
//   - no substring-based classification.
//
// Inputs:
//   - owning test, observed/expected strings and diagnostic coordinate.
//
// Returns:
//   - no value; a mismatch terminates the test.
//
// Errors:
//   - assertion failure only.
//
// Determinism:
//   - exact byte sequence equality.
//
// Complexity:
//   - Time O(L) for L compared bytes, Space O(1).
//
// Notes:
//   - use only where a stable row/field diagnostic is intentionally tested.
//
// AI-Hints:
//   - never use this assertion instead of errors.Is for sentinel tests.
func mustEqualString(t *testing.T, got, want string, field string) {
	t.Helper() // Attribute the assertion to its caller.
	if got != want {
		t.Fatalf("%s: got %q want %q", field, got, want)
	}
}
