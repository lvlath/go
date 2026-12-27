// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test protects exact arithmetic, mask counts and invariants.
// All tests cross the public facade; the rational reference shares no grid decoder.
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
	mustEqualReport(t, got.Model, got.Baseline)
	mustEqualResult(t, got, oracle(self, 10))
}

// TestScoreBinaryRandomOracle covers all exponent bands, variable masks and histogram resolutions.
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
	mustEqualReport(t, stress.Model, historical.Model)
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
