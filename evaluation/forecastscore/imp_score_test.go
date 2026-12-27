// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test protects exact arithmetic, mask counts and invariants.
// All tests cross the public facade; the rational reference shares no grid decoder.
//
// AI-Hints:
//   - assert exact published bits, not a tolerance that hides small Gain or ECE.
package forecastscore_test

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// TestScoreBinaryGolden verifies the hand-computed nine-row contract, including empty bins.
func TestScoreBinaryGolden(t *testing.T) {
	rows := goldenRows()
	got := mustScore(t, rows, 2)
	want := forecastscore.Result{Rows: 9, Models: 6, Baselines: 6, Targets: 7, ModelTargets: 5, BaselineTargets: 5, Paired: 4, Events: 2,
		Defined: true, Observed: .5, Gain: .125, Included: []bool{true, true, true, true, false, false, false, false, false},
		Model:    forecastscore.Report{Mean: .5, Brier: .125, Bins: []forecastscore.Bin{{Count: 1, Defined: true}, {Count: 3, Events: 2, Mean: 2.0 / 3, Observed: 2.0 / 3, Defined: true}}},
		Baseline: forecastscore.Report{Mean: .5, Brier: .25, Bins: []forecastscore.Bin{{}, {Count: 4, Events: 2, Mean: .5, Observed: .5, Defined: true}}}}
	mustEqualResult(t, got, want)
	mustEqualResult(t, got, oracle(rows, 2))
}

// TestScoreBinarySmallGain protects effects invisible in the two rounded Brier scores.
func TestScoreBinarySmallGain(t *testing.T) {
	rows := []forecastscore.BinaryRow{fullRow(1, 1, false), fullRow(0, math.Ldexp(1, -30), false)}
	got := mustScore(t, rows, 10)
	mustEqualFloat(t, got.Model.Brier, .5, "model Brier")
	mustEqualFloat(t, got.Baseline.Brier, .5, "baseline Brier")
	mustEqualFloat(t, got.Gain, math.Ldexp(1, -61), "small gain")
	mustEqualResult(t, got, oracle(rows, 10))
}

// TestScoreBinaryECERounding checks that an ECE hidden by rounded bin means survives.
func TestScoreBinaryECERounding(t *testing.T) {
	rows := []forecastscore.BinaryRow{fullRow(.5, .5, false), fullRow(math.Nextafter(.5, 1), .5, true)}
	got := mustScore(t, rows, 1)
	mustEqualFloat(t, got.Model.Bins[0].Mean, .5, "rounded bin mean")
	mustEqualFloat(t, got.Model.Bins[0].Observed, .5, "rounded frequency")
	mustEqualFloat(t, got.Model.ECE, math.Ldexp(1, -54), "exact ECE")
	mustEqualResult(t, got, oracle(rows, 1))
}

// TestScoreBinaryBoundaryThreeTenths isolates the rounded product trap from other rows.
func TestScoreBinaryBoundaryThreeTenths(t *testing.T) {
	got := mustScore(t, []forecastscore.BinaryRow{fullRow(.3, math.Nextafter(.3, 1), true)}, 10)
	if got.Model.Bins[2].Count != 1 || got.Model.Bins[3].Defined || got.Baseline.Bins[3].Count != 1 {
		t.Fatalf("wrong membership: %+v %+v", got.Model.Bins, got.Baseline.Bins)
	}
}

// TestScoreBinaryBoundaryOracle exercises every interior boundary at all selected resolutions.
func TestScoreBinaryBoundaryOracle(t *testing.T) {
	for _, bins := range []int{1, 2, 3, 7, 10, 16, forecastscore.MaxBins} {
		rows := []forecastscore.BinaryRow{fullRow(0, 1, true), fullRow(math.Copysign(0, -1), math.SmallestNonzeroFloat64, false), fullRow(math.Nextafter(1, 0), 1, false)}
		for j := 1; j < bins; j++ {
			p := float64(j) / float64(bins)
			rows = append(rows, fullRow(math.Nextafter(p, 0), p, false), fullRow(p, math.Nextafter(p, 1), true), fullRow(math.Nextafter(p, 1), math.Nextafter(p, 0), false))
		}
		mustEqualResult(t, mustScore(t, rows, bins), oracle(rows, bins))
	}
}

// TestScoreBinarySubnormalTies checks exact subnormal inputs, both rounding directions and positive zero.
func TestScoreBinarySubnormalTies(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	for _, rows := range [][]forecastscore.BinaryRow{
		{fullRow(s, 0, false)}, {fullRow(s, 0, false), fullRow(0, 0, false)},
		{fullRow(s, 0, false), fullRow(2*s, 0, false)}, {fullRow(0, s, false)},
		{fullRow(s, 0, true), fullRow(0, s, false)},
		{fullRow(math.Ldexp(1, -537), 0, false)},                       // smallest representable squared loss
		{fullRow(math.Ldexp(1, -538), 0, false)},                       // squared loss below half a subnormal
		{fullRow(math.Ldexp(1, -537), 0, false), fullRow(0, 0, false)}, // exact squared tie to zero
		{fullRow(math.Ldexp(1, -537), 0, false), fullRow(math.Ldexp(1, -537), 0, false), fullRow(math.Ldexp(1, -537), 0, false), fullRow(0, 0, false)},
	} {
		mustEqualResult(t, mustScore(t, rows, 2), oracle(rows, 2))
	}
	got := mustScore(t, []forecastscore.BinaryRow{fullRow(s, 0, false), fullRow(0, 0, false)}, 1)
	mustEqualFloat(t, got.Model.Mean, 0, "half-subnormal mean")
	mustEqualFloat(t, got.Model.ECE, 0, "half-subnormal ECE")
	mustEqualFloat(t, got.Gain, 0, "negative underflow gain")
	got = mustScore(t, []forecastscore.BinaryRow{fullRow(s, 0, false), fullRow(2*s, 0, false)}, 1)
	mustEqualFloat(t, got.Model.Mean, 2*s, "ties-even upper subnormal")
}

// TestScoreBinaryInvariants defends permutation, duplication, side exchange and self-comparison.
func TestScoreBinaryInvariants(t *testing.T) {
	rows := goldenRows()
	original := mustScore(t, rows, 10)
	// Reverse the entire input, preserving the schedule size and all mask relationships.
	reversed := append([]forecastscore.BinaryRow(nil), rows...)
	for i, j := 0, len(reversed)-1; i < j; i, j = i+1, j-1 {
		reversed[i], reversed[j] = reversed[j], reversed[i]
	}
	want := original
	want.Included = make([]bool, len(rows))
	for i := range rows {
		want.Included[i] = original.Included[len(rows)-1-i]
	}
	mustEqualResult(t, mustScore(t, reversed, 10), want)
	// Duplicate complete rows, not merely the paired observations.
	duplicated := append(append([]forecastscore.BinaryRow(nil), rows...), rows...)
	want = original
	want.Rows *= 2
	want.Models *= 2
	want.Baselines *= 2
	want.Targets *= 2
	want.ModelTargets *= 2
	want.BaselineTargets *= 2
	want.Paired *= 2
	want.Events *= 2
	want.Included = append(append([]bool(nil), original.Included...), original.Included...)
	want.Model.Bins = append([]forecastscore.Bin(nil), original.Model.Bins...)
	want.Baseline.Bins = append([]forecastscore.Bin(nil), original.Baseline.Bins...)
	for j := range want.Model.Bins {
		want.Model.Bins[j].Count *= 2
		want.Model.Bins[j].Events *= 2
		want.Baseline.Bins[j].Count *= 2
		want.Baseline.Bins[j].Events *= 2
	}
	mustEqualResult(t, mustScore(t, duplicated, 10), want)
	// Swap forecasts and their own masks; coverage and reports must swap accordingly.
	swapped := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range swapped {
		r := &swapped[i]
		r.Model, r.Baseline = r.Baseline, r.Model
		r.ModelValid, r.BaselineValid = r.BaselineValid, r.ModelValid
	}
	want = original
	want.Model, want.Baseline = original.Baseline, original.Model
	want.Models, want.Baselines = original.Baselines, original.Models
	want.ModelTargets, want.BaselineTargets = original.BaselineTargets, original.ModelTargets
	want.Gain = -original.Gain
	mustEqualResult(t, mustScore(t, swapped, 10), want)
	// Self-comparison inherits the candidate's independent availability, not the old baseline mask.
	self := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range self {
		self[i].Baseline = self[i].Model
		self[i].BaselineValid = self[i].ModelValid
	}
	got := mustScore(t, self, 10)
	mustEqualFloat(t, got.Gain, 0, "self gain")
	mustEqualReport(t, got.Model, got.Baseline, "self report")
	mustEqualResult(t, got, oracle(self, 10))
}

// TestScoreBinaryRandomOracle samples exponent bands, variable masks and histogram resolutions.
func TestScoreBinaryRandomOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(51, 1074))
	for k := 0; k < 20; k++ {
		rows := make([]forecastscore.BinaryRow, 96+k)
		for i := range rows {
			// Sample arbitrary binary64 values in [0,1] through independent bit patterns.
			p := math.Float64frombits(rng.Uint64() % (math.Float64bits(1) + 1))
			q := math.Float64frombits(rng.Uint64() % (math.Float64bits(1) + 1))
			r := fullRow(p, q, rng.Uint64()%3 == 0)
			mask := rng.Uint64() % 8
			r.ModelValid = mask&1 != 0
			r.BaselineValid = mask&2 != 0
			r.EventValid = mask&4 != 0
			if !r.ModelValid {
				r.Model = math.NaN()
			}
			if !r.BaselineValid {
				r.Baseline = math.Inf(-1)
			}
			rows[i] = r
		}
		bins := 1 + rng.IntN(40)
		mustEqualResult(t, mustScore(t, rows, bins), oracle(rows, bins))
	}
}

// FuzzScoreBinaryOracle checks bounded valid shapes and arbitrary probability bit patterns.
func FuzzScoreBinaryOracle(f *testing.F) {
	f.Add(uint64(0), math.Float64bits(.3), uint8(7), uint8(9))
	f.Add(uint64(1), math.Float64bits(1), uint8(5), uint8(0))
	f.Add(math.Float64bits(.5), math.Float64bits(math.Nextafter(.5, 1)), uint8(15), uint8(1))
	f.Fuzz(func(t *testing.T, a, b uint64, mask, width uint8) {
		limit := math.Float64bits(1) + 1
		p, q := math.Float64frombits(a%limit), math.Float64frombits(b%limit)
		r := fullRow(p, q, mask&8 != 0)
		r.ModelValid = mask&1 != 0
		r.BaselineValid = mask&2 != 0
		r.EventValid = mask&4 != 0
		if !r.ModelValid {
			r.Model = math.NaN()
		}
		if !r.BaselineValid {
			r.Baseline = math.Inf(1)
		}
		rows := []forecastscore.BinaryRow{r, fullRow(q, p, !r.Event)}
		bins := 1 + int(width%32)
		mustEqualResult(t, mustScore(t, rows, bins), oracle(rows, bins))
	})
}

// TestScoreBinaryAllMaskPatterns verifies all eight independent availability combinations.
// A hidden positive outcome and hidden nonfinite probabilities must never affect loss.
func TestScoreBinaryAllMaskPatterns(t *testing.T) {
	rows := make([]forecastscore.BinaryRow, 8)
	for mask := range rows {
		r := fullRow(.25, .75, true)
		r.ModelValid = mask&1 != 0
		r.BaselineValid = mask&2 != 0
		r.EventValid = mask&4 != 0
		if !r.ModelValid {
			r.Model = math.NaN()
		}
		if !r.BaselineValid {
			r.Baseline = math.Inf(-1)
		}
		rows[mask] = r
	}
	got := mustScore(t, rows, 4)
	if got.Rows != 8 || got.Models != 4 || got.Baselines != 4 || got.Targets != 4 ||
		got.ModelTargets != 2 || got.BaselineTargets != 2 || got.Paired != 1 || got.Events != 1 {
		t.Fatalf("incorrect mask lattice: %+v", got)
	}
	mustEqualFloat(t, got.Model.Brier, 9.0/16, "model square")
	mustEqualFloat(t, got.Baseline.Brier, 1.0/16, "baseline square")
	mustEqualFloat(t, got.Gain, -.5, "negative gain")
	mustEqualResult(t, got, oracle(rows, 4))
}

// TestScoreBinarySquaredUnderflow anchors the rounding law independently of the rational oracle.
// A squared 2^-537 is exactly the minimum subnormal; half of it ties to even zero.
func TestScoreBinarySquaredUnderflow(t *testing.T) {
	p := math.Ldexp(1, -537)
	got := mustScore(t, []forecastscore.BinaryRow{fullRow(p, 0, false)}, 1)
	mustEqualFloat(t, got.Model.Brier, math.SmallestNonzeroFloat64, "smallest square")
	mustEqualFloat(t, got.Gain, -math.SmallestNonzeroFloat64, "negative representable gain")
	got = mustScore(t, []forecastscore.BinaryRow{fullRow(p, 0, false), fullRow(0, 0, false)}, 1)
	mustEqualFloat(t, got.Model.Brier, 0, "half subnormal square")
	mustEqualFloat(t, got.Gain, 0, "negative half subnormal gain")
}

// TestScoreBinaryPartitionIndependence proves that bin resolution affects calibration
// evidence but never the shared cohort, exact Brier sums, means, or signed advantage.
// Opposite residuals in a single bin cancel; splitting the bin exposes both gaps.
func TestScoreBinaryPartitionIndependence(t *testing.T) {
	rows := []forecastscore.BinaryRow{fullRow(.25, .5, false), fullRow(.75, .5, true)}
	coarse := mustScore(t, rows, 1)
	fine := mustScore(t, rows, 2)
	mustEqualResult(t, coarse, oracle(rows, 1))
	mustEqualResult(t, fine, oracle(rows, 2))
	mustEqualFloat(t, coarse.Model.ECE, 0, "one-bin cancellation")
	mustEqualFloat(t, fine.Model.ECE, .25, "separate calibration gaps")
	mustEqualFloat(t, coarse.Model.Brier, fine.Model.Brier, "partition-independent Brier")
	mustEqualFloat(t, coarse.Gain, fine.Gain, "partition-independent gain")
}

// TestScoreBinaryPooledCalibration demonstrates that even weighted fold ECE cannot
// reconstruct pooled ECE: opposite residuals in the same bin must cancel before Abs.
// Replay disjoint raw rows on one identical partition instead of merging reports.
func TestScoreBinaryPooledCalibration(t *testing.T) {
	first := []forecastscore.BinaryRow{fullRow(.5, .25, false)}
	second := []forecastscore.BinaryRow{fullRow(.5, .25, true), fullRow(.5, .25, true)}
	a := mustScore(t, first, 2)
	b := mustScore(t, second, 2)
	rows := append(append([]forecastscore.BinaryRow(nil), first...), second...)
	pooled := mustScore(t, rows, 2)
	mustEqualResult(t, pooled, oracle(rows, 2))
	mustEqualFloat(t, a.Model.ECE, .5, "first period ECE")
	mustEqualFloat(t, b.Model.ECE, .5, "second period ECE")
	mustEqualFloat(t, pooled.Model.ECE, 1.0/6, "pooled ECE")
	mustEqualFloat(t, pooled.Model.Brier, .25, "pooled Brier")
}

// TestScoreBinaryStressPreservesReferenceAvailability protects fixed-cohort comparisons.
// An explicitly zero reference is a real forecast only on the original eligible cohort;
// promoting an absent historical reference to valid would silently add a positive event.
func TestScoreBinaryStressPreservesReferenceAvailability(t *testing.T) {
	rows := []forecastscore.BinaryRow{
		fullRow(.25, .5, false), fullRow(.75, .5, true),
		{Model: .75, Baseline: math.NaN(), Event: true, ModelValid: true, EventValid: true},
	}
	historical := mustScore(t, rows, 2)
	stressRows := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range stressRows {
		// Leave the unavailable reference and its independent flag untouched.
		if stressRows[i].BaselineValid {
			stressRows[i].Baseline = 0
		}
	}
	stress := mustScore(t, stressRows, 2)
	mustEqualResult(t, stress, oracle(stressRows, 2))
	mustEqualReport(t, stress.Model, historical.Model, "stress Model")
	mustEqualFloat(t, stress.Baseline.Brier, .5, "zero comparator equals prevalence")
	if stress.Paired != historical.Paired || stress.Events != historical.Events || !slices.Equal(stress.Included, historical.Included) {
		t.Fatal("zero comparator changed the historical cohort")
	}
	// Deliberately show the changed experiment when the caller supplies a new available reference.
	stressRows[2].Baseline, stressRows[2].BaselineValid = 0, true
	expanded := mustScore(t, stressRows, 2)
	if expanded.Paired != 3 || expanded.Events != 2 || !expanded.Included[2] {
		t.Fatal("new reference availability must change the reported cohort")
	}
	mustEqualResult(t, expanded, oracle(stressRows, 2))
}

// TestScoreBinaryExponentBands checks representative significands in every normal exponent band.
// Each probability is evaluated alone so a large unrelated loss cannot hide a decoder defect.
//
// Implementation:
//   - Stage 1: Construct powers, adjacent values and midpoints with math.Ldexp/Nextafter.
//   - Stage 2: Compare both event states against the independent rational reference.
//   - Stage 3: Compare the singleton Mean bit-for-bit with the admitted probability.
//
// Behavior highlights:
//   - positive-event gain against zero preserves the linear term for tiny p.
//
// Inputs:
//   - all 1022 full normal bands below one, plus subnormal endpoints and one.
//
// Returns:
//   - a failing test on any bit discrepancy; the singleton check includes exponent and outcome coordinates.
//
// Errors:
//   - no scoring errors are expected for this admitted finite domain.
//
// Determinism:
//   - ascending exponents and a fixed set of probes; no random sampling.
//
// Complexity:
//   - O(E*s) scoring calls at fixed widths, E=1022 and s=4 probes per band.
//
// Notes:
//   - the test generates values with math.Ldexp, not the production decoder.
//
// AI-Hints:
//   - combining all tiny probabilities into one report can hide a wrong grid shift.
func TestScoreBinaryExponentBands(t *testing.T) {
	// IEEE normal unbiased exponents spanning complete bands within [0,1).
	const minNormalExponent, maxFullExponent = -1022, -1
	const bins = 3
	for exponent := minNormalExponent; exponent <= maxFullExponent; exponent++ {
		// An exact power of two and its next power delimit a normal exponent band.
		lo := math.Ldexp(1, exponent)
		hi := math.Ldexp(1, exponent+1)
		// Cover the first, next, middle and last representable significands in this band.
		probes := [...]float64{lo, math.Nextafter(lo, hi), math.Ldexp(1.5, exponent), math.Nextafter(hi, lo)}
		for _, p := range probes {
			// Exercise both P and D-P without allowing a second row to mask an error.
			for _, event := range []bool{false, true} {
				rows := []forecastscore.BinaryRow{fullRow(p, 0, event)}
				got := mustScore(t, rows, bins)
				// The singleton mean is exactly its probability, regardless of event.
				if math.Float64bits(got.Model.Mean) != math.Float64bits(p) {
					t.Fatalf("exponent=%d p=%016x event=%t mean=%016x", exponent, math.Float64bits(p), event, math.Float64bits(got.Model.Mean))
				}
				// Compare all fields against rational arithmetic, not only the singleton mean.
				mustEqualResult(t, got, oracle(rows, bins))
			}
		}
	}
	// The zero class and the transition from largest subnormal to smallest normal
	// require no hidden leading bit in the subnormal representation.
	s := math.SmallestNonzeroFloat64
	minNormal := math.Ldexp(1, minNormalExponent)
	for _, p := range []float64{math.Copysign(0, -1), 0, s, 2 * s, minNormal / 2, math.Nextafter(minNormal, 0), minNormal, 1} {
		for _, event := range []bool{false, true} {
			rows := []forecastscore.BinaryRow{fullRow(p, 0, event)}
			mustEqualResult(t, mustScore(t, rows, bins), oracle(rows, bins))
		}
	}
}

// TestScoreBinaryNestedPartitionRefinement checks the exact coarsening law of equal-width bins.
// Splitting every coarse interval into smaller intervals cannot reduce exact ECE.
//
// Implementation:
//   - Stage 1: Select asymmetric probabilities around rational and dyadic boundaries.
//   - Stage 2: Score the same rows at each nested resolution and compare to the oracle.
//   - Stage 3: Reconcile coarse counts/events and verify invariant Brier/Gain and monotone ECE.
//
// Behavior highlights:
//   - the triangle inequality applies only to nested, not arbitrary partitions.
//
// Inputs:
//   - nine common observations and one unavailable event, with resolutions 5,10,20,40.
//
// Returns:
//   - exact count and rounded-metric assertions for both independently occupied histograms.
//
// Errors:
//   - none expected; the masked row contributes coverage only.
//
// Determinism:
//   - fixed original row order and exact interval boundaries.
//
// Complexity:
//   - O(n+b) per scoring call; reference membership checks O(n*b).
//
// Notes:
//   - compare published ECE with <= because independent nearest-even rounding is monotone.
//
// AI-Hints:
//   - never infer bin means from averages of already rounded finer-bin means.
func TestScoreBinaryNestedPartitionRefinement(t *testing.T) {
	// Use opposite calibration residuals and probabilities on both sides of exact 0.3.
	rows := []forecastscore.BinaryRow{
		fullRow(0, 1, false), fullRow(.3, .8, true), fullRow(math.Nextafter(.3, 1), .1, false),
		fullRow(.5, .5, true), fullRow(.5, .4, false), fullRow(.7, .15, true),
		fullRow(math.Nextafter(1, 0), .25, false), fullRow(1, 0, true), fullRow(.2, .9, true),
		{Model: .4, Baseline: .5, ModelValid: true, BaselineValid: true},
	}
	const initialBins, splitFactor = 5, 2
	// Obtain the initial coarse report and keep its independently computed reference.
	coarse := mustScore(t, rows, initialBins)
	mustEqualResult(t, coarse, oracle(rows, initialBins))
	for _, bins := range []int{10, 20, 40} {
		fine := mustScore(t, rows, bins)
		mustEqualResult(t, fine, oracle(rows, bins))
		// A new diagnostic partition cannot change the paired cohort or squared score.
		if !slices.Equal(coarse.Included, fine.Included) || coarse.Paired != fine.Paired {
			t.Fatalf("partition %d changed the cohort", bins)
		}
		mustEqualFloat(t, fine.Gain, coarse.Gain, "partition Gain")
		for _, side := range [][2]forecastscore.Report{{coarse.Model, fine.Model}, {coarse.Baseline, fine.Baseline}} {
			// Compare each side separately; the same events may occupy different bins.
			low, high := side[0], side[1]
			mustEqualFloat(t, high.Brier, low.Brier, "partition Brier")
			mustEqualFloat(t, high.Mean, low.Mean, "partition Mean")
			if high.ECE < low.ECE {
				t.Fatalf("nested refinement %d decreased ECE: %.17g -> %.17g", bins, low.ECE, high.ECE)
			}
			for j, bin := range low.Bins {
				// Each coarse interval is the disjoint union of exactly two finer intervals.
				left, right := high.Bins[j*splitFactor], high.Bins[j*splitFactor+1]
				if bin.Count != left.Count+right.Count || bin.Events != left.Events+right.Events {
					t.Fatalf("partition %d bin %d lost membership", bins, j)
				}
			}
		}
		// Use this refinement as the coarse partition for the next iteration.
		coarse = fine
	}
}

// TestScoreBinaryRareEventScale verifies exact constant forecasts at a realistic audit size.
// The engineered fixture reproduces only the documented event count, not historical source data.
//
// Implementation:
//   - Stage 1: Distribute 593 known positive outcomes across 23,898 synthetic scheduled rows.
//   - Stage 2: Compare zero against an independently frozen dyadic probability of 1/32.
//   - Stage 3: Verify analytic integer-ratio scores, gain, prevalence, and independent bin totals.
//
// Behavior highlights:
//   - the reference and zero forecasts occupy different bins; event counts agree.
//
// Inputs:
//   - complete common mask, fixed prior numerator/denominator and 1024 bins.
//
// Returns:
//   - bit-exact checks against independently derived small integer numerators.
//
// Errors:
//   - none expected; the largest admitted histogram is intentional.
//
// Determinism:
//   - distribute events by exact integer quotient transitions.
//
// Complexity:
//   - O(n+b) at fixed widths, O(n+b) output and O(b*W) private accumulator bits.
//
// Notes:
//   - this tests arithmetic/coverage at scale, not the ranking or dependence of actual windows.
//
// AI-Hints:
//   - a test-period prevalence is not an admissible automatically fitted reference.
func TestScoreBinaryRareEventScale(t *testing.T) {
	const scheduled, events, priorDenominator = 23898, 593, 32
	const prior = 1.0 / priorDenominator
	rows := make([]forecastscore.BinaryRow, scheduled)
	for i := range rows {
		// Exactly events quotient transitions occur; no outcome changes the frozen forecast.
		event := (i+1)*events/scheduled != i*events/scheduled
		rows[i] = fullRow(0, prior, event)
	}
	got := mustScore(t, rows, forecastscore.MaxBins)
	if !got.Defined || got.Paired != scheduled || got.Events != events {
		t.Fatalf("rare-event cohort: paired=%d events=%d defined=%t", got.Paired, got.Events, got.Defined)
	}
	// With q=1/d, the reference squared-error numerator is H*(d-1)^2+(n-H).
	// All integer quantities below fit exactly in float64 before the sole division.
	const d = priorDenominator
	const squareDenominator = d * d * scheduled
	const referenceNumerator = events*(d-1)*(d-1) + scheduled - events
	mustEqualFloat(t, got.Model.Brier, float64(events)/scheduled, "zero Brier")
	mustEqualFloat(t, got.Observed, float64(events)/scheduled, "prevalence")
	mustEqualFloat(t, got.Baseline.Brier, float64(referenceNumerator)/squareDenominator, "frozen Brier")
	mustEqualFloat(t, got.Gain, float64(referenceNumerator-events*d*d)/squareDenominator, "exact constant Gain")
	mustEqualFloat(t, got.Model.ECE, float64(events)/scheduled, "zero ECE")
	mustEqualFloat(t, got.Baseline.ECE, float64(scheduled-events*d)/(d*scheduled), "frozen ECE")
	// The exact dyadic prior belongs to interval 32; zero belongs to interval 0.
	const priorBin = forecastscore.MaxBins / d
	if got.Model.Bins[0].Count != scheduled || got.Model.Bins[0].Events != events ||
		got.Baseline.Bins[priorBin].Count != scheduled || got.Baseline.Bins[priorBin].Events != events {
		t.Fatal("constant forecasts lost independent bin occupancy")
	}
}
