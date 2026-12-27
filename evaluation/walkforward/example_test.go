// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test demonstrates independent, executable admission workflows.
// Fixtures are engineered to resemble real operational schedules, not historical records.
package walkforward_test

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/evaluation/walkforward"
)

// ExampleSplit_expandingDemandForecast demonstrates successive load-forecast releases.
// A utility forecasts reconciled two-hour demand in MW; a meter may finalize late.
// Scenario:
//   - Fit a constant baseline at hour 8, then refit at hour 16 with expanding history.
//   - Fit an additive bias correction on frozen calibration forecasts only.
//   - Evaluate both frozen alternatives on the identical mature Test cohort.
//
// Implementation:
//   - Stage 1: Prepare the explicit issue schedule and separate target registry.
//   - Stage 2: At each training cutoff fit on Train/CanScore; at each calibration
//     cutoff estimate the mean residual against that frozen training baseline.
//   - Stage 3: Freeze both estimates for Test before attaching its target metadata;
//     compare both absolute errors on Test/CanScore and report independent counts.
//
// Behavior highlights: a correction may hurt on one fold and help on another.
// Inputs: sixteen engineered two-hour issue records, target MW and finalization hours.
// Returns: standard output with cohort counts, fitted values and held-out MAEs.
// Errors: any Split error aborts the example; empty fit or score cohorts are not divided.
// Determinism: two predeclared windows and original issue order; no random fitting.
// Complexity: O(n) time per fold and O(n) detached admissions and snapshots.
// Notes: this constant model is an illustrative forecast, not a utility dispatch policy.
// AI-Hints: freeze the schedule and model identity; do not select the correction by Test MAE.
func ExampleSplit_expandingDemandForecast() {
	// The synthetic registry contains final target values and release times in hours.
	data := []struct {
		issue, horizon, label int64
		mw                    int
	}{
		{0, 2, 2, 420}, {2, 4, 4, 460}, {4, 6, 9, 500}, {6, 8, 8, 540},
		{8, 10, 10, 580}, {10, 12, 12, 620}, {12, 14, 14, 610}, {14, 16, 16, 570},
		{16, 18, 19, 530}, {18, 20, 20, 490}, {20, 22, 25, 470}, {22, 24, 24, 450},
		{24, 26, 26, 430}, {26, 28, 28, 440}, {28, 30, 30, 480}, {30, 32, 32, 520},
	}
	// Materialize only issue-time evidence; outcome flags and times remain zero.
	rows := make([]walkforward.Observation, len(data))
	for i, d := range data {
		rows[i] = walkforward.Observation{Issue: d.issue, HorizonEnd: d.horizon, FeaturesReady: true, FeaturesAt: d.issue}
	}
	// Precommit both folds; gaps reserve deployment time, not extra maturity time.
	windows := []walkforward.Window{
		{Start: 0, TrainEnd: 8, CalibrationStart: 10, CalibrationEnd: 16, TestStart: 18, TestEnd: 24, MaxRows: len(rows)},
		{Start: 0, TrainEnd: 16, CalibrationStart: 18, CalibrationEnd: 24, TestStart: 26, TestEnd: 32, MaxRows: len(rows)},
	}
	ctx := context.Background()
	for version, w := range windows {
		// First establish the issue projection with no outcome information.
		issueView, err := walkforward.Split(ctx, rows, w)
		if err != nil {
			fmt.Println("issue admission:", err)
			return
		}
		// At TrainEnd only finalized labels can become visible to the fit.
		snapshot := append([]walkforward.Observation(nil), rows...)
		for i, d := range data {
			if d.label <= w.TrainEnd {
				snapshot[i].LabelReady, snapshot[i].LabelAt = true, d.label
			}
		}
		train, err := walkforward.Split(ctx, snapshot, w)
		if err != nil {
			fmt.Println("training admission:", err)
			return
		}
		var trainCount, trainSum int
		for i, a := range train.Rows {
			// Only admissible training labels enter the fitted constant.
			if a.Role == walkforward.Train && a.CanScore {
				trainCount++
				trainSum += data[i].mw
			}
		}
		if trainCount == 0 {
			fmt.Println("no training targets")
			return
		}
		baseline := float64(trainSum) / float64(trainCount)
		// Freeze calibration forecasts from the baseline before opening their labels.
		calibrationForecasts := make([]float64, len(rows))
		for i, a := range issueView.Rows {
			if a.Role == walkforward.Calibration && a.CanIssue {
				calibrationForecasts[i] = baseline
			}
		}
		// Reconcile the snapshot at CalibrationEnd without altering its Train cutoff.
		for i, d := range data {
			if d.label <= w.CalibrationEnd {
				snapshot[i].LabelReady, snapshot[i].LabelAt = true, d.label
			}
		}
		calibration, err := walkforward.Split(ctx, snapshot, w)
		if err != nil {
			fmt.Println("calibration admission:", err)
			return
		}
		var calCount int
		var residualSum float64
		for i, a := range calibration.Rows {
			// Calibrate only on previously issuable, now mature calibration rows.
			if a.Role == walkforward.Calibration && a.CanScore {
				calCount++
				residualSum += float64(data[i].mw) - calibrationForecasts[i]
			}
		}
		if calCount == 0 {
			fmt.Println("no calibration targets")
			return
		}
		corrected := baseline + residualSum/float64(calCount)
		// At TestStart freeze both model values; the issue projection is outcome-free.
		var testIssued int
		model, base := make([]float64, len(rows)), make([]float64, len(rows))
		for i, a := range issueView.Rows {
			if a.Role == walkforward.Test && a.CanIssue {
				testIssued++
				model[i], base[i] = corrected, baseline
			}
		}
		// Retrospective reconciliation includes late labels for a complete reason audit.
		// These labels cannot alter the original period cutoffs or frozen predictions.
		for i, d := range data {
			snapshot[i].LabelReady, snapshot[i].LabelAt = true, d.label
		}
		audit, err := walkforward.Split(ctx, snapshot, w)
		if err != nil {
			fmt.Println("score admission:", err)
			return
		}
		var testScored, lateTrain int
		var modelLoss, baseLoss float64
		for i, a := range audit.Rows {
			// An explicit check protects the frozen projection from outcome-dependent selection.
			if a.Role != issueView.Rows[i].Role || a.CanIssue != issueView.Rows[i].CanIssue {
				fmt.Println("issuance changed")
				return
			}
			if a.Role == walkforward.Train && a.Reason == walkforward.LateLabel {
				lateTrain++
			}
			if a.Role == walkforward.Test && a.CanScore {
				testScored++
				modelLoss += math.Abs(float64(data[i].mw) - model[i])
				baseLoss += math.Abs(float64(data[i].mw) - base[i])
			}
		}
		if testScored == 0 {
			fmt.Println("no test targets")
			return
		}
		// Publish both alternatives; no winner selection or refit uses Test outcomes.
		fmt.Printf("version=%d train-end=%d train=%d late=%d calibration=%d test=%d/%d\n", version+1, w.TrainEnd, trainCount, lateTrain, calCount, testScored, testIssued)
		fmt.Printf("baseline=%.2f corrected=%.2f MW test MAE baseline=%.2f corrected=%.2f MW\n", baseline, corrected, baseLoss/float64(testScored), modelLoss/float64(testScored))
	}
	// Output:
	// version=1 train-end=8 train=3 late=1 calibration=3 test=2/3
	// baseline=473.33 corrected=600.00 MW test MAE baseline=20.00 corrected=130.00 MW
	// version=2 train-end=16 train=8 late=0 calibration=2 test=3/3
	// baseline=537.50 corrected=470.00 MW test MAE baseline=57.50 corrected=30.00 MW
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
// only the issue-time projection, then inspect retrospective reason counts per role after reconciliation.
// The two calls deliberately use different label snapshots; no issue-time prediction
// is cancelled based on an incident that has not yet been confirmed.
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
		rows[i] = walkforward.Observation{Issue: issue, HorizonEnd: issue + 1, FeaturesReady: d.featuresReady, FeaturesAt: d.featuresAt}
	}
	w := walkforward.Window{Start: 0, TrainEnd: 5, CalibrationStart: 5, CalibrationEnd: 10, TestStart: 10, TestEnd: 15, MaxRows: len(rows)}
	// Collect scheduled dispatch eligibility before attaching any final incident metadata.
	ctx := context.Background()
	issueView, err := walkforward.Split(ctx, rows, w)
	if err != nil {
		fmt.Println("issue admission:", err)
		return
	}
	var issued, scored [walkforward.Test + 1]int
	for _, a := range issueView.Rows {
		if a.CanIssue {
			issued[a.Role]++
		}
	}
	// Reconcile a detached snapshot so the issue-time metadata remains unchanged.
	auditRows := append([]walkforward.Observation(nil), rows...)
	for i, d := range data {
		auditRows[i].LabelReady, auditRows[i].LabelAt = d.labelReady, d.labelAt
	}
	result, err := walkforward.Split(ctx, auditRows, w)
	if err != nil {
		fmt.Println("retrospective admission:", err)
		return
	}
	var reasons [walkforward.LateLabel + 1]int
	for i, a := range result.Rows {
		// A missing or delayed incident label must not change a past dispatch opportunity.
		if a.Role != issueView.Rows[i].Role || a.CanIssue != issueView.Rows[i].CanIssue {
			fmt.Println("issuance changed")
			return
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
