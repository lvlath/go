// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test demonstrates independent, executable admission workflows.
// Fixtures are engineered to resemble real operational schedules, not historical records.
package walkforward_test

import (
	"context"
	"fmt"

	"github.com/lvlath/go/evaluation/walkforward"
)

// ExampleSplit_expandingDemandForecast demonstrates successive electricity demand fits.
// Scenario:
//   - A grid operator schedules two-hour-ahead demand estimates, in MW, every two hours.
//   - A meter reconciliation delay can make a completed interval unfit for retraining.
//   - The first model is fitted at hour 8; the next model is fitted at hour 16, using
//     an expanding history. Calibration and test retain separate fixed cutoffs.
//
// Process:
//   - Prepare sixteen original issue records with independently finalized meter targets.
//   - Fit a transparent constant-demand baseline on Train/CanScore at each origin.
//   - Report held-out issue and score counts without selecting forecasts by their outcomes.
//
// Complexity: O(n) per split and per baseline fit; O(n) detached admissions.
// AI-Hints: a new origin creates a new model version, never a revision of old forecasts.
func ExampleSplit_expandingDemandForecast() {
	// Values are synthetic reconciled demand observations. Label times are in hours.
	data := []struct {
		issue, horizon, label int64
		mw                    int
	}{
		{0, 2, 2, 420}, {2, 4, 4, 460}, {4, 6, 9, 500}, {6, 8, 8, 540},
		{8, 10, 10, 580}, {10, 12, 12, 620}, {12, 14, 14, 610}, {14, 16, 16, 570},
		{16, 18, 19, 530}, {18, 20, 20, 490}, {20, 22, 25, 470}, {22, 24, 24, 450},
		{24, 26, 26, 430}, {26, 28, 28, 440}, {28, 30, 30, 480}, {30, 32, 32, 520},
	}
	rows := make([]walkforward.Observation, len(data))
	// Preserve the original schedule and keep the actual meter readings outside Split.
	for i, d := range data {
		rows[i] = walkforward.Observation{Issue: d.issue, HorizonEnd: d.horizon, FeaturesReady: true, FeaturesAt: d.issue, LabelReady: true, LabelAt: d.label}
	}
	windows := []walkforward.Window{
		{Start: 0, TrainEnd: 8, CalibrationStart: 10, CalibrationEnd: 16, TestStart: 18, TestEnd: 24, MaxRows: len(rows)},
		{Start: 0, TrainEnd: 16, CalibrationStart: 18, CalibrationEnd: 24, TestStart: 26, TestEnd: 32, MaxRows: len(rows)},
	}
	for version, w := range windows {
		result, err := walkforward.Split(context.Background(), rows, w)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		// Fit the baseline only at the training cutoff using the admitted target values.
		var trainCount, trainSum, testIssued, testScored, lateTrain int
		for i, a := range result.Rows {
			if a.Role == walkforward.Train && a.CanScore {
				trainCount++
				trainSum += data[i].mw
			}
			if a.Role == walkforward.Train && a.Reason == walkforward.LateLabel {
				lateTrain++
			}
			if a.Role == walkforward.Test && a.CanIssue {
				testIssued++
			}
			if a.Role == walkforward.Test && a.CanScore {
				testScored++
			}
		}
		if trainCount == 0 {
			fmt.Println("no training targets")
			return
		}
		// Freeze the forecast baseline independently for this version; do not fit on Test.
		baseline := float64(trainSum) / float64(trainCount)
		fmt.Printf("version=%d train-end=%d train=%d late=%d baseline=%.2f MW test-issued=%d test-scored=%d\n", version+1, w.TrainEnd, trainCount, lateTrain, baseline, testIssued, testScored)
	}
	// Output:
	// version=1 train-end=8 train=3 late=1 baseline=473.33 MW test-issued=3 test-scored=2
	// version=2 train-end=16 train=8 late=0 baseline=537.50 MW test-issued=3 test-scored=3
}

// ExampleSplit_rollingColdChain demonstrates a fixed-length refrigeration history.
// Scenario:
//   - A cold-storage operator predicts the next five-minute maximum temperature.
//   - Following a door-maintenance event, a rolling 25-minute fit replaces stale history.
//   - Delayed temperature reconciliation and reserved deployment gaps remain explicit.
//
// Process: compare two windows, aggregate only admitted training targets, and report
// the oldest retained observation, calibration eligibility and held-out coverage.
// Complexity: O(n) per fixed-origin split and aggregation.
// AI-Hints: a rolling window is a new caller-specified schedule, not a slice of accepted rows.
func ExampleSplit_rollingColdChain() {
	// Tenths of a degree Celsius keep the engineered sensor fixture exact.
	data := []struct {
		minute, finalAt int64
		peakTenths      int
	}{
		{0, 5, 36}, {5, 10, 37}, {10, 15, 39}, {15, 28, 45},
		{20, 25, 42}, {25, 30, 41}, {30, 35, 39}, {35, 40, 38},
		{40, 45, 34}, {45, 50, 33}, {50, 55, 35}, {55, 60, 36},
		{60, 65, 35}, {65, 70, 37}, {70, 77, 38}, {75, 80, 40},
	}
	const predictionMinutes int64 = 5
	rows := make([]walkforward.Observation, len(data))
	for i, d := range data {
		// The five-minute risk window is fixed irrespective of the eventual peak.
		rows[i] = walkforward.Observation{Issue: d.minute, HorizonEnd: d.minute + predictionMinutes, FeaturesReady: true, FeaturesAt: d.minute, LabelReady: true, LabelAt: d.finalAt}
	}
	windows := []walkforward.Window{
		{Start: 0, TrainEnd: 25, CalibrationStart: 30, CalibrationEnd: 40, TestStart: 45, TestEnd: 55, MaxRows: len(rows)},
		{Start: 20, TrainEnd: 45, CalibrationStart: 50, CalibrationEnd: 60, TestStart: 65, TestEnd: 75, MaxRows: len(rows)},
	}
	for _, w := range windows {
		result, err := walkforward.Split(context.Background(), rows, w)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		var trainCount, trainSum, calibration, testIssued, testScored, embargo int
		var first int64
		for i, a := range result.Rows {
			if a.Role == walkforward.Train && a.CanScore {
				if trainCount == 0 {
					first = rows[i].Issue
				}
				trainCount++
				trainSum += data[i].peakTenths
			}
			if a.Role == walkforward.Calibration && a.CanScore {
				calibration++
			}
			if a.Role == walkforward.Test && a.CanIssue {
				testIssued++
			}
			if a.Role == walkforward.Test && a.CanScore {
				testScored++
			}
			if a.Reason == walkforward.Embargo {
				embargo++
			}
		}
		if trainCount == 0 {
			fmt.Println("no training targets")
			return
		}
		// The operational baseline uses the recent admitted peaks; gaps do not mature old labels.
		mean := float64(trainSum) / (10 * float64(trainCount))
		fmt.Printf("train=[%d,%d) oldest=%d n=%d mean=%.2f C calibration=%d test=%d/%d embargo=%d\n", w.Start, w.TrainEnd, first, trainCount, mean, calibration, testScored, testIssued, embargo)
	}
	// Output:
	// train=[0,25) oldest=0 n=4 mean=3.85 C calibration=2 test=2/2 embargo=2
	// train=[20,45) oldest=20 n=5 mean=3.88 C calibration=2 test=1/2 embargo=2
}

// ExampleSplit_groupedMarketHorizons demonstrates synchronized instrument/horizon opportunities.
// Scenario: two synthetic venue instruments share each five-minute decision timestamp;
// one uses a five-minute maximum risk window and the other uses ten minutes. The
// slower horizon can cross a period boundary even when an early target is observed.
// Process: build six indivisible issue groups with stable keys, compare each role and
// independent score mask, and preserve the original groups for downstream cohorts.
// Complexity: O(n) admission and reporting, O(n) output.
// AI-Hints: never split a same-Issue group between training and calibration to balance counts.
func ExampleSplit_groupedMarketHorizons() {
	const (
		shortKey uint64 = 101
		longKey  uint64 = 202
	)
	// Both target availability coordinates are engineered independently of their risk end.
	groups := []struct{ issue, shortLabel, longLabel int64 }{
		{0, 4, 8}, {5, 10, 8}, {10, 15, 20}, {15, 20, 17}, {20, 25, 29}, {25, 30, 27},
	}
	rows := make([]walkforward.Observation, 0, 2*len(groups))
	for _, g := range groups {
		// Key 101 and 202 distinguish simultaneous opportunities, not chronological roles.
		rows = append(rows,
			walkforward.Observation{Issue: g.issue, Key: shortKey, HorizonEnd: g.issue + 5, FeaturesReady: true, FeaturesAt: g.issue, LabelReady: true, LabelAt: g.shortLabel},
			walkforward.Observation{Issue: g.issue, Key: longKey, HorizonEnd: g.issue + 10, FeaturesReady: true, FeaturesAt: g.issue, LabelReady: true, LabelAt: g.longLabel},
		)
	}
	w := walkforward.Window{Start: 0, TrainEnd: 10, CalibrationStart: 10, CalibrationEnd: 20, TestStart: 20, TestEnd: 30, MaxRows: len(rows)}
	result, err := walkforward.Split(context.Background(), rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var shortScored, longScored int
	for i, g := range groups {
		// Consume both independent masks; simultaneous issues must retain a common role.
		short, long := result.Rows[2*i], result.Rows[2*i+1]
		if short.Role != long.Role || !short.CanIssue || !long.CanIssue {
			fmt.Println("inconsistent issue group")
			return
		}
		if short.CanScore {
			shortScored++
		}
		if long.CanScore {
			longScored++
		}
		fmt.Printf("minute=%d role=%d short-score=%t long-score=%t long-reason=%d\n", g.issue, short.Role, short.CanScore, long.CanScore, long.Reason)
	}
	fmt.Printf("matured short=%d long=%d scheduled-per-instrument=%d\n", shortScored, longScored, len(groups))
	// Output:
	// minute=0 role=1 short-score=true long-score=true long-reason=1
	// minute=5 role=1 short-score=true long-score=false long-reason=6
	// minute=10 role=2 short-score=true long-score=true long-reason=1
	// minute=15 role=2 short-score=true long-score=false long-reason=6
	// minute=20 role=3 short-score=true long-score=true long-reason=1
	// minute=25 role=3 short-score=true long-score=false long-reason=6
	// matured short=6 long=3 scheduled-per-instrument=6
}

// ExampleSplit_delayedTelemetry demonstrates a service-level incident forecast audit.
// Scenario: a reliability team schedules one decision per minute using queue metrics
// and independently finalized incident labels. Missing metrics and late collection
// differ from missing or late incident confirmations. Forecasts remain scheduled even
// when the postmortem target cannot be scored by its period's cutoff.
// Process: preserve all fifteen scheduled records, count dispatch eligibility using
// only the issue-time projection, then inspect retrospective reason counts per role.
// Complexity: O(n) time and O(n) output; fixed-size counters are O(1).
// AI-Hints: never cancel a forecast because an incident label will arrive late.
func ExampleSplit_delayedTelemetry() {
	// The issue is the row index in this complete synthetic one-minute schedule.
	data := []struct {
		featuresReady bool
		featuresAt    int64
		labelReady    bool
		labelAt       int64
	}{
		{true, 0, true, 1}, {true, 2, true, 2}, {false, 0, false, 0}, {true, 3, false, 0}, {true, 4, true, 6},
		{true, 5, true, 6}, {true, 6, true, 7}, {true, 8, true, 8}, {true, 8, false, 0}, {true, 9, true, 11},
		{true, 10, true, 11}, {false, 0, true, 12}, {true, 12, true, 13}, {true, 13, true, 16}, {true, 14, true, 15},
	}
	rows := make([]walkforward.Observation, len(data))
	for i, d := range data {
		// One-minute target horizon is predeclared; unavailable times stay zero.
		issue := int64(i)
		rows[i] = walkforward.Observation{Issue: issue, HorizonEnd: issue + 1, FeaturesReady: d.featuresReady, FeaturesAt: d.featuresAt, LabelReady: d.labelReady, LabelAt: d.labelAt}
	}
	w := walkforward.Window{Start: 0, TrainEnd: 5, CalibrationStart: 5, CalibrationEnd: 10, TestStart: 10, TestEnd: 15, MaxRows: len(rows)}
	result, err := walkforward.Split(context.Background(), rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var issued, scored [4]int
	var reasons [9]int
	for _, a := range result.Rows {
		// Issue-time dispatch would inspect only Role and CanIssue.
		if a.CanIssue {
			issued[a.Role]++
		}
		// These counters belong exclusively to the later audit process.
		if a.CanScore {
			scored[a.Role]++
		}
		reasons[a.Reason]++
	}
	for _, role := range []walkforward.Role{walkforward.Train, walkforward.Calibration, walkforward.Test} {
		fmt.Printf("role=%d issued=%d scored=%d scheduled=5\n", role, issued[role], scored[role])
	}
	fmt.Printf("missing-features(%d)=%d late-features(%d)=%d missing-label(%d)=%d late-label(%d)=%d\n", walkforward.MissingFeatures, reasons[walkforward.MissingFeatures], walkforward.LateFeatures, reasons[walkforward.LateFeatures], walkforward.MissingLabel, reasons[walkforward.MissingLabel], walkforward.LateLabel, reasons[walkforward.LateLabel])
	// Output:
	// role=1 issued=3 scored=1 scheduled=5
	// role=2 issued=4 scored=2 scheduled=5
	// role=3 issued=4 scored=3 scheduled=5
	// missing-features(4)=2 late-features(5)=2 missing-label(7)=2 late-label(8)=3
}

// ExampleSplit_earlyStopBoundary demonstrates selection-bias protection in market research.
// Scenario: a four-hour risk policy is fixed before forecasting. Training ends at noon
// (minute 720). Two opportunities issued at 11:55 have the same risk end, but one
// hits its stop at 11:58 and the other remains unresolved. Both must be purged, while
// the 08:00 issue with risk end exactly at noon remains eligible.
// Process: construct twelve scheduled opportunities across three periods, compare a
// deliberately defective label-only count with the valid training cohort and expose
// the three boundary records. This is an audit, not a simulated trading policy.
// Complexity: O(n) time and O(n) detached output.
// AI-Hints: a fast stop cannot grant an exemption to a predetermined four-hour horizon.
func ExampleSplit_earlyStopBoundary() {
	const fourHours int64 = 240
	data := []struct {
		issue int64
		key   uint64
		ready bool
		label int64
	}{
		{0, 0, true, 100}, {120, 0, true, 350}, {240, 0, true, 470}, {480, 0, true, 720},
		{715, 0, true, 718}, {715, 1, false, 0}, {750, 0, true, 980}, {1000, 0, true, 1240},
		{1200, 0, true, 1440}, {1470, 0, true, 1710}, {1800, 0, true, 2000}, {1920, 0, true, 2160},
	}
	rows := make([]walkforward.Observation, len(data))
	for i, d := range data {
		// The label time never changes the scheduled four-hour maximum exposure.
		rows[i] = walkforward.Observation{Issue: d.issue, Key: d.key, HorizonEnd: d.issue + fourHours, FeaturesReady: true, FeaturesAt: d.issue, LabelReady: d.ready, LabelAt: d.label}
	}
	w := walkforward.Window{Start: 0, TrainEnd: 720, CalibrationStart: 750, CalibrationEnd: 1440, TestStart: 1470, TestEnd: 2160, MaxRows: len(rows)}
	result, err := walkforward.Split(context.Background(), rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var issued, scored, defectiveLabelOnly, overlap int
	for i, a := range result.Rows {
		if a.Role != walkforward.Train {
			continue
		}
		if a.CanIssue {
			issued++
			// Negative control only: this unsafe historical policy ignores the risk end.
			if rows[i].LabelReady && rows[i].LabelAt <= w.TrainEnd {
				defectiveLabelOnly++
			}
		}
		if a.CanScore {
			scored++
		}
		if a.Reason == walkforward.Overlap {
			overlap++
		}
		if rows[i].Issue >= 480 {
			fmt.Printf("minute=%d key=%d horizon=%d role=%d reason=%d issue=%t score=%t\n", rows[i].Issue, rows[i].Key, rows[i].HorizonEnd, a.Role, a.Reason, a.CanIssue, a.CanScore)
		}
	}
	fmt.Printf("train issued=%d scored=%d overlap=%d defective-label-only=%d\n", issued, scored, overlap, defectiveLabelOnly)
	// Output:
	// minute=480 key=0 horizon=720 role=1 reason=1 issue=true score=true
	// minute=715 key=0 horizon=955 role=1 reason=6 issue=true score=false
	// minute=715 key=1 horizon=955 role=1 reason=6 issue=true score=false
	// train issued=6 scored=4 overlap=2 defective-label-only=5
}
