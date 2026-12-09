// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package montecarlo_test verifies dependency error identity at reduction boundaries.
// The actual stats.Moments implementation supplies every accumulator state.
package montecarlo_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/stochastic/montecarlo"
)

// TestReducerAddDependencyOverflowPreservesCount checks the saturated count guard.
// A real accumulator is built by merging constant blocks, not by mutating internals.
// Implementation: construct MaxUint64 observations and attempt one further update.
// Behavior highlights: the error must classify both driver and dependency overflow.
// Inputs: one finite coordinate and a saturated real stats.Moments.
// Returns: no value; count or moment mutation on failure is rejected.
// Errors: montecarlo.ErrOverflow and stats.ErrOverflow via errors.Is.
// Determinism: exact constant observations and a fixed merge sequence.
// Complexity: O(64) fixture operations, O(1) storage; one kernel update.
// Notes: ordinary Run cannot schedule a path after its final uint64 path ID.
// AI-Hints: test the actual dependency guard without a counter mutation or giant loop.
func TestReducerAddDependencyOverflowPreservesCount(t *testing.T) {
	const observation = 2.0
	moments := momentsWithMaxCount(t, observation)
	count, err := montecarlo.AddMomentsForTest([]*stats.Moments{moments}, math.MaxUint64, []float64{observation})
	mustErrorIs(t, err, montecarlo.ErrOverflow)
	mustErrorIs(t, err, stats.ErrOverflow)
	if count != math.MaxUint64 {
		t.Fatalf("reducer count wrapped or changed: %d", count)
	}
	summary, err := moments.Summary(1) // Verify the dependency's rejected update did not mutate state.
	if err != nil {
		t.Fatal(err)
	}
	if summary.Count != math.MaxUint64 || summary.Mean != observation || summary.Variance != 0 {
		t.Fatalf("saturated accumulator changed after rejection: %+v", summary)
	}
}

// TestReducerAddDependencyNonfinitePreservesCount checks defensive error translation.
// A nonfinite row normally fails in the worker, before the reducer is reached.
// Implementation: update a singleton column with each nonfinite value and retry.
// Behavior highlights: failed updates preserve the count and earlier observations.
// Inputs: one initialized real accumulator and one invalid coordinate per subtest.
// Returns: no value; missing causes or changed statistics fail the test.
// Errors: montecarlo.ErrNonFinite joined with stats.ErrNonFinite.
// Determinism: serial updates to an independent accumulator for each invalid value.
// Complexity: Time O(1), Space O(1) per subtest.
// Notes: this is not a claim of arbitrary multi-coordinate rollback on malformed state.
// AI-Hints: use public Run tests to protect the worker's all-coordinate finite gate.
func TestReducerAddDependencyNonfinitePreservesCount(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value float64
	}{
		{"nan", math.NaN()}, {"positive-infinity", math.Inf(1)}, {"negative-infinity", math.Inf(-1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var moments stats.Moments
			if err := moments.Update(4); err != nil {
				t.Fatal(err)
			}
			columns := []*stats.Moments{&moments}
			count, err := montecarlo.AddMomentsForTest(columns, 1, []float64{tc.value})
			mustErrorIs(t, err, montecarlo.ErrNonFinite)
			mustErrorIs(t, err, stats.ErrNonFinite)
			if count != 1 {
				t.Fatalf("invalid row advanced count to %d", count)
			}
			// Retry with an ordinary finite observation and compare an independent oracle.
			count, err = montecarlo.AddMomentsForTest(columns, count, []float64{8})
			if err != nil || count != 2 {
				t.Fatalf("valid retry: count=%d error=%v", count, err)
			}
			var result montecarlo.Result
			if err := montecarlo.SummarizeMomentsForTest(columns, count, &result); err != nil {
				t.Fatal(err)
			}
			mustEqualInt(t, len(result.Mean), 1, "mean dimension")
			mustEqualInt(t, len(result.SampleVariance), 1, "variance dimension")
			mustEqualInt(t, len(result.MeanStandardError), 1, "standard error dimension")
			closeFloat(t, result.Mean[0], 6)
			closeFloat(t, result.SampleVariance[0], 8)
			closeFloat(t, result.MeanStandardError[0], 2)
		})
	}
}

// TestReducerAddDependencyDomainPreservesCause covers an absent accumulator.
// A nil stats.Moments receiver is a genuine dependency domain error, not a mock.
// Implementation: pass one nil column with a finite coordinate to the real reducer.
// Behavior highlights: the reducer must preserve the cause and not advance count.
// Inputs: a single nil accumulator and a finite row.
// Returns: no value; classification or count violations fail the test.
// Errors: montecarlo.ErrDomain and stats.ErrNilInput.
// Determinism: fixed invalid private state; no goroutines.
// Complexity: Time O(1), Space O(1).
// Notes: the production constructor always creates non-nil distinct accumulators.
// AI-Hints: no fault-injection interface is needed in the production hot loop.
func TestReducerAddDependencyDomainPreservesCause(t *testing.T) {
	count, err := montecarlo.AddMomentsForTest([]*stats.Moments{nil}, 0, []float64{7})
	mustErrorIs(t, err, montecarlo.ErrDomain)
	mustErrorIs(t, err, stats.ErrNilInput)
	if count != 0 {
		t.Fatalf("absent accumulator advanced count to %d", count)
	}
}

// TestReducerSummaryLateDomainFailureIsAtomic protects all three public vectors.
// A valid first column is followed by an absent or undersampled accumulator.
// Implementation: initialize a valid column, supply invalid second-column state,
// and verify that previously owned output vectors remain untouched on failure.
// Behavior highlights: temporary statistics must never escape a failed summary.
// Inputs: a two-observation valid column, invalid second column, and prior output.
// Returns: no value; unexpected publication or missing causes fail the test.
// Errors: ErrDomain joined with stats.ErrNilInput or ErrInsufficientSamples.
// Determinism: the failed column follows a valid one in ascending feature order.
// Complexity: Time O(1), Space O(1) for this two-feature fixture.
// Notes: the claimed reducer count is intentionally inconsistent in the fixture;
// valid public Run results cannot produce it after complete-row reduction.
// AI-Hints: use fresh Result in public calls; preexisting vectors here detect writes.
func TestReducerSummaryLateDomainFailureIsAtomic(t *testing.T) {
	var valid, insufficient stats.Moments
	for _, value := range []float64{1, 3} {
		if err := valid.Update(value); err != nil {
			t.Fatal(err)
		}
	}
	if err := insufficient.Update(9); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		column *stats.Moments
		cause  error
	}{
		{"nil-column", nil, stats.ErrNilInput},
		{"insufficient-column", &insufficient, stats.ErrInsufficientSamples},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Sentinels in the caller-owned vectors expose premature assignment or mutation.
			result := &montecarlo.Result{
				Mean: []float64{101, 102}, SampleVariance: []float64{201, 202},
				MeanStandardError: []float64{301, 302},
			}
			err := montecarlo.SummarizeMomentsForTest([]*stats.Moments{&valid, tc.column}, 2, result)
			mustErrorIs(t, err, montecarlo.ErrDomain)
			mustErrorIs(t, err, tc.cause)
			for index, vector := range [][]float64{result.Mean, result.SampleVariance, result.MeanStandardError} {
				mustEqualInt(t, len(vector), 2, "unchanged vector dimension")
				for column, value := range vector {
					want := float64(100*(index+1) + column + 1)
					if value != want {
						t.Fatalf("failed summary changed vector %d column %d: %g want %g", index, column, value, want)
					}
				}
			}
		})
	}
}
