//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Binary forecast audit connects temporal admission, probability scoring and
// absolute loss on the same equipment-monitoring opportunities.
// Run explicitly: go run examples/binary_forecast_audit.go
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/evaluation/walkforward"
)

const (
	trainEnd  = 8
	testStart = 12
	testEnd   = 28
	bins      = 4
	// Probabilities are specified in sixteenths. The independent witnesses
	// below enumerate integer residuals rather than reusing rounded scores.
	probabilityUnits   = 16
	pairedCount        = 11
	eventCount         = 3
	modelAbsoluteUnits = 38
	baseAbsoluteUnits  = 58
	modelSquaredUnits  = 186
	baseSquaredUnits   = 620
	calibrationUnits   = 26
)

// fixture constructs engineered next-hour failure observations, not historical data.
// Horizons and recorded predictions are fixed independently of the later outcomes.
// Time and space O(n) for the original schedule.
func fixture() ([]walkforward.Observation, []bool, []float64) {
	observations := make([]walkforward.Observation, testEnd)
	outcomes := make([]bool, testEnd)
	forecasts := []float64{1.0 / 16, 2.0 / 16, 12.0 / 16, 1.0 / 16, 4.0 / 16, 10.0 / 16, 2.0 / 16, 6.0 / 16,
		4.0 / 16, 2.0 / 16, 14.0 / 16, 2.0 / 16, 8.0 / 16, 4.0 / 16, 1.0 / 16, 12.0 / 16}
	for i := range observations {
		// Label maturity is the next hour; zero is a real coordinate.
		hour := int64(i)
		observations[i] = walkforward.Observation{Issue: hour, HorizonEnd: hour + 1,
			FeaturesReady: true, FeaturesAt: hour, LabelReady: true, LabelAt: hour + 1}
	}
	// One mature training event fixes the reference at 1/8 before test begins.
	outcomes[2] = true
	for _, index := range []int{2, 5, 10, 15} {
		outcomes[testStart+index] = true
	}
	// Missing features prevent issuance; missing label and overlap prevent scoring.
	observations[testStart+3].FeaturesReady = false
	observations[testStart+3].FeaturesAt = 0
	observations[testStart+8].LabelReady = false
	observations[testStart+8].LabelAt = 0
	observations[testStart+15].HorizonEnd = testEnd + 1
	return observations, outcomes, forecasts
}

// frozenRate uses only mature training rows admitted by the temporal owner.
// Held-out outcomes are never consulted. Returns the rate and its source counts.
// Time O(n), space O(1), no model state is retained.
func frozenRate(split walkforward.Result, outcomes []bool) (float64, int, int, error) {
	if len(split.Rows) != len(outcomes) {
		return 0, 0, 0, fmt.Errorf("historical alignment mismatch")
	}
	hits, total := 0, 0
	for i, a := range split.Rows {
		if a.Role != walkforward.Train || !a.CanScore {
			continue
		}
		total++
		if outcomes[i] {
			hits++
		}
	}
	if total == 0 {
		return 0, 0, 0, fmt.Errorf("no mature historical observations")
	}
	return float64(hits) / float64(total), hits, total, nil
}

// scoringRows translates test admission to two independent forecast masks and a label mask.
// Issuance uses Role/CanIssue only; CanScore belongs exclusively to retrospective evaluation.
// O(n) time and storage; both scoring packages receive identical input flags and values.
func scoringRows(split walkforward.Result, outcomes []bool, forecasts []float64, prior float64) ([]forecastscore.BinaryRow, []pairedloss.Row, []int, error) {
	if len(split.Rows) != len(outcomes) || len(forecasts) != testEnd-testStart {
		return nil, nil, nil, fmt.Errorf("held-out alignment mismatch")
	}
	rows := make([]forecastscore.BinaryRow, 0, len(forecasts))
	lossRows := make([]pairedloss.Row, 0, len(forecasts))
	hours := make([]int, 0, len(forecasts))
	for i, a := range split.Rows {
		if a.Role != walkforward.Test {
			continue
		}
		index := i - testStart
		if index < 0 || index >= len(forecasts) {
			return nil, nil, nil, fmt.Errorf("test role outside forecast schedule at %d", i)
		}
		// Separate forecast-store outages occur at two different original indices.
		modelValid := a.CanIssue && index != 13
		baselineValid := a.CanIssue && index != 6
		r := forecastscore.BinaryRow{Model: math.NaN(), Baseline: math.NaN(), ModelValid: modelValid, BaselineValid: baselineValid, EventValid: a.CanScore}
		if modelValid {
			r.Model = forecasts[index]
		}
		if baselineValid {
			r.Baseline = prior
		}
		// Read the target only after retrospective temporal admission.
		actual := math.NaN()
		if r.EventValid {
			r.Event = outcomes[i]
			actual = 0
			if r.Event {
				actual = 1
			}
		}
		rows = append(rows, r)
		lossRows = append(lossRows, pairedloss.Row{Actual: actual, Model: r.Model, Baseline: r.Baseline, ActualValid: r.EventValid, ModelValid: r.ModelValid, BaselineValid: r.BaselineValid})
		hours = append(hours, i)
	}
	if len(rows) != len(forecasts) {
		return nil, nil, nil, fmt.Errorf("incomplete held-out schedule")
	}
	return rows, lossRows, hours, nil
}

// verifyFutureIsolation changes future label evidence and verifies unchanged historical
// fitting and issuance-time predictions. This does not prove actual source provenance.
// O(n) work and detached temporary data.
func verifyFutureIsolation(ctx context.Context, obs []walkforward.Observation, outcomes []bool, forecasts []float64, window walkforward.Window, original []forecastscore.BinaryRow, prior float64) error {
	changedObs := slices.Clone(obs)
	changedOutcomes := slices.Clone(outcomes)
	for i := testStart; i < len(changedObs); i++ {
		changedObs[i].LabelReady = false
		changedObs[i].LabelAt = 0
		changedOutcomes[i] = !changedOutcomes[i]
	}
	changed, err := walkforward.Split(ctx, changedObs, window)
	if err != nil {
		return err
	}
	rate, _, _, err := frozenRate(changed, changedOutcomes)
	if err != nil {
		return err
	}
	if rate != prior {
		return fmt.Errorf("held-out labels altered historical reference")
	}
	rows, _, _, err := scoringRows(changed, changedOutcomes, forecasts, rate)
	if err != nil {
		return err
	}
	if len(rows) != len(original) {
		return fmt.Errorf("held-out schedule changed")
	}
	for i, r := range rows {
		old := original[i]
		if r.EventValid || r.ModelValid != old.ModelValid || r.BaselineValid != old.BaselineValid ||
			math.Float64bits(r.Model) != math.Float64bits(old.Model) || math.Float64bits(r.Baseline) != math.Float64bits(old.Baseline) {
			return fmt.Errorf("future label changed issuance at index %d", i)
		}
	}
	return nil
}

// verifyScores checks common-mask identity and independently enumerated loss witnesses.
// All expected ratios are formed directly from integer totals; O(n+b) time.
func verifyScores(binary, zero forecastscore.Result, absolute pairedloss.Result, hours []int) error {
	if !binary.Defined || !zero.Defined || !absolute.LossDefined || binary.Paired != pairedCount || binary.Events != eventCount || zero.Paired != pairedCount || zero.Events != eventCount || absolute.PairedCount != pairedCount {
		return fmt.Errorf("invalid common coverage")
	}
	if binary.Rows != testEnd-testStart || binary.Models != 14 || binary.Baselines != 14 || binary.Targets != 13 ||
		binary.ModelTargets != 12 || binary.BaselineTargets != 12 ||
		len(binary.Model.Bins) != bins || len(binary.Baseline.Bins) != bins || len(zero.Model.Bins) != bins || len(zero.Baseline.Bins) != bins ||
		len(absolute.RowDelta) != len(hours) || len(hours) != binary.Rows {
		return fmt.Errorf("invalid report shape or independent coverage")
	}
	if !slices.Equal(binary.Included, absolute.Paired) || !slices.Equal(binary.Included, zero.Included) || len(hours) != len(binary.Included) {
		return fmt.Errorf("score cohort mismatch")
	}
	for i, hour := range hours {
		// Rejected hours: missing sensors, reference outage, missing target, candidate outage, overlap.
		want := hour != 15 && hour != 18 && hour != 20 && hour != 25 && hour != 27
		if binary.Included[i] != want || (!want && math.Float64bits(absolute.RowDelta[i]) != 0) {
			return fmt.Errorf("unexpected admission at hour %d", hour)
		}
	}
	const absoluteDenominator = probabilityUnits * pairedCount
	const squaredDenominator = probabilityUnits * absoluteDenominator
	for _, check := range []struct {
		name      string
		got, want float64
	}{
		{"model Brier", binary.Model.Brier, float64(modelSquaredUnits) / squaredDenominator},
		{"base Brier", binary.Baseline.Brier, float64(baseSquaredUnits) / squaredDenominator},
		{"Brier gain", binary.Gain, float64(baseSquaredUnits-modelSquaredUnits) / squaredDenominator},
		{"model ECE", binary.Model.ECE, float64(calibrationUnits) / absoluteDenominator},
		{"base ECE", binary.Baseline.ECE, float64(calibrationUnits) / absoluteDenominator},
		{"model MAE", absolute.ModelMAE, float64(modelAbsoluteUnits) / absoluteDenominator},
		{"base MAE", absolute.BaseMAE, float64(baseAbsoluteUnits) / absoluteDenominator},
		{"MAE gain", absolute.Gain, float64(baseAbsoluteUnits-modelAbsoluteUnits) / absoluteDenominator},
		{"zero Brier", zero.Baseline.Brier, float64(eventCount) / pairedCount},
		{"zero gain", zero.Gain, float64(eventCount*probabilityUnits*probabilityUnits-modelSquaredUnits) / squaredDenominator},
		{"same model Brier", zero.Model.Brier, binary.Model.Brier},
	} {
		if math.Float64bits(check.got) != math.Float64bits(check.want) {
			return fmt.Errorf("%s: got %.17g want %.17g", check.name, check.got, check.want)
		}
	}
	// Independent model and reference histograms must preserve occupancy and events.
	wantCounts := [bins]int{5, 2, 2, 2}
	wantEvents := [bins]int{0, 0, 1, 2}
	for j, bin := range binary.Model.Bins {
		if bin.Count != wantCounts[j] || bin.Events != wantEvents[j] || !bin.Defined {
			return fmt.Errorf("model bin %d mismatch", j)
		}
	}
	for j, bin := range binary.Baseline.Bins {
		if j == 0 {
			if bin.Count != pairedCount || bin.Events != eventCount || !bin.Defined {
				return fmt.Errorf("reference bin mismatch")
			}
		} else if bin != (forecastscore.Bin{}) {
			return fmt.Errorf("unexpected occupied reference bin %d", j)
		}
	}
	return nil
}

// run executes admission, comparison, independent witnesses and reporting.
// All errors propagate to main; PASS is emitted only after every check succeeds.
func run(ctx context.Context) error {
	obs, outcomes, forecasts := fixture()
	window := walkforward.Window{Start: 0, TrainEnd: trainEnd, CalibrationStart: trainEnd, CalibrationEnd: testStart, TestStart: testStart, TestEnd: testEnd, MaxRows: len(obs)}
	split, err := walkforward.Split(ctx, obs, window)
	if err != nil {
		return err
	}
	prior, hits, total, err := frozenRate(split, outcomes)
	if err != nil {
		return err
	}
	if hits != 1 || total != trainEnd || prior != .125 {
		return fmt.Errorf("unexpected frozen prior")
	}
	rows, lossRows, hours, err := scoringRows(split, outcomes, forecasts, prior)
	if err != nil {
		return err
	}
	if err := verifyFutureIsolation(ctx, obs, outcomes, forecasts, window, rows, prior); err != nil {
		return err
	}
	binary, err := forecastscore.ScoreBinary(ctx, rows, bins)
	if err != nil {
		return err
	}
	absolute, err := pairedloss.ScoreRows(ctx, lossRows)
	if err != nil {
		return err
	}
	stressRows := slices.Clone(rows)
	for i := range stressRows {
		if stressRows[i].BaselineValid {
			stressRows[i].Baseline = 0
		}
	}
	zero, err := forecastscore.ScoreBinary(ctx, stressRows, bins)
	if err != nil {
		return err
	}
	if err := verifyScores(binary, zero, absolute, hours); err != nil {
		return err
	}
	fmt.Printf("training=%d/%d frozen=%.3f future-label-isolation=true\n", hits, total, prior)
	fmt.Printf("test scheduled=%d model=%d baseline=%d targets=%d paired=%d events=%d\n", binary.Rows, binary.Models, binary.Baselines, binary.Targets, binary.Paired, binary.Events)
	for i, included := range binary.Included {
		if !included {
			a := split.Rows[hours[i]]
			fmt.Printf("excluded hour=%d issue=%t score=%t model=%t baseline=%t\n", hours[i], a.CanIssue, a.CanScore, rows[i].ModelValid, rows[i].BaselineValid)
		}
	}
	fmt.Printf("Brier candidate=%.6f prior=%.6f gain=%+.6f zero=%.6f\n", binary.Model.Brier, binary.Baseline.Brier, binary.Gain, zero.Baseline.Brier)
	fmt.Printf("MAE candidate=%.6f prior=%.6f gain=%+.6f\n", absolute.ModelMAE, absolute.BaseMAE, absolute.Gain)
	fmt.Printf("ECE candidate=%.6f prior=%.6f; equal calibration error is not equal Brier\n", binary.Model.ECE, binary.Baseline.ECE)
	for j, bin := range binary.Model.Bins {
		fmt.Printf("bin=%d count=%d events=%d mean=%.4f observed=%.4f\n", j, bin.Count, bin.Events, bin.Mean, bin.Observed)
	}
	fmt.Println("PASS binary_forecast_audit")
	return nil
}

// main returns a nonzero process status after any unsuccessful audit.
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// training=1/8 frozen=0.125 future-label-isolation=true
// test scheduled=16 model=14 baseline=14 targets=13 paired=11 events=3
// excluded hour=15 issue=false score=false model=false baseline=false
// excluded hour=18 issue=true score=true model=true baseline=false
// excluded hour=20 issue=true score=false model=true baseline=true
// excluded hour=25 issue=true score=true model=false baseline=true
// excluded hour=27 issue=true score=false model=true baseline=true
// Brier candidate=0.066051 prior=0.220170 gain=+0.154119 zero=0.272727
// MAE candidate=0.215909 prior=0.329545 gain=+0.113636
// ECE candidate=0.147727 prior=0.147727; equal calibration error is not equal Brier
// bin=0 count=5 events=0 mean=0.1000 observed=0.0000
// bin=1 count=2 events=0 mean=0.3125 observed=0.0000
// bin=2 count=2 events=1 mean=0.5625 observed=0.5000
// bin=3 count=2 events=2 mean=0.8125 observed=1.0000
// PASS binary_forecast_audit
