// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test demonstrates public training and frozen inference workflows.
// All observations below are engineered, in explicit physical units, not private logs.
package gbdt_test

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/lvlath/go/ml/gbdt"
)

// ExampleFit_quoteQuality demonstrates a quality gate for a market-data collector.
// A downstream consumer wants to defer decisions when a snapshot is unlikely to
// remain usable over its decision interval, rather than equating price with freshness.
// Scenario:
//   - Each historical row contains snapshot age (ms) and spread (ticks).
//   - A separate completed feed audit supplies the binary usable/not-usable label.
//   - A later block of four probes is not included in training or quantile construction.
//   - A usable-but-old snapshot in that block exposes the operational cost of refresh decisions.
//
// Process:
//   - Train four shallow rounds with a minimum population of two per child.
//   - Inspect the first split and report unpenalized training loss.
//   - Score incoming probes and apply an externally fixed 0.65 eligibility cutoff.
//   - Only after predictions are frozen, join a separate quality ledger and count
//     bad snapshots admitted versus usable snapshots unnecessarily refreshed.
//
// Use case: prioritize refresh/reconciliation requests before downstream processing.
// Notes: fixture labels are engineered; a quality score does not certify feed integrity.
func ExampleFit_quoteQuality() {
	ctx := context.Background()
	// Historical age and spread vary independently; some fresh but wide snapshots fail.
	x := []float64{
		12, 1, 26, 2, 45, 1, 18, 5, 52, 2, 74, 3,
		81, 1, 115, 2, 140, 4, 210, 2, 65, 5, 155, 1,
		230, 6, 34, 3, 105, 5, 300, 7, 58, 1, 192, 3,
	}
	y := []uint8{1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}
	plan := gbdt.Plan{Rounds: 4, Depth: 2, Bins: 6, MinLeaf: 2, LearnRate: 0.5, Lambda: 1, MinGain: 0, MaxCells: 128, MaxNodes: 28}
	fit, err := gbdt.Fit(ctx, gbdt.Data{Rows: len(y), Cols: 2, X: x, Y: y}, plan)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	root, ok := fit.Model.Node(0, 0)
	if !ok || root.Leaf {
		fmt.Println("missing or terminal root")
		return
	}
	featureNames := []string{"age-ms", "spread-ticks"}
	fmt.Printf("quality train=%d rounds=%d loss=%.3f->%.3f root=%s<=%.0f\n", len(y), len(fit.TreeNodes), fit.Loss[0], fit.Loss[len(fit.Loss)-1], featureNames[root.Feature], root.Threshold)
	// The live feed supplies only current feature values, never future labels.
	probes := []float64{32, 1, 29, 6, 165, 1, 260, 5}
	pred, err := fit.Model.Predict(ctx, probes, 4)
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	const eligibility = 0.65
	// These outcomes describe a later completed feed audit. They are never used to
	// select the cutoff or prepare features for the already-issued predictions.
	auditedUsable := []bool{true, false, true, false}
	var admitted, badAdmitted, usableRefreshed int
	for i, prob := range pred.Probability {
		action := "refresh"
		if prob >= eligibility {
			action = "eligible"
			admitted++
			if !auditedUsable[i] {
				badAdmitted++
			}
		} else if auditedUsable[i] {
			// Refreshing a usable quote is an opportunity cost, not a bad feed observation.
			usableRefreshed++
		}
		fmt.Printf("quote age=%3.0fms spread=%.0f p-usable=%.3f action=%s\n", probes[2*i], probes[2*i+1], prob, action)
	}
	// Keep both decision errors visible rather than optimizing only training loss.
	fmt.Printf("quality audited=%d admitted=%d bad-admitted=%d usable-refreshed=%d\n", len(auditedUsable), admitted, badAdmitted, usableRefreshed)
	// Output:
	// quality train=18 rounds=4 loss=0.693->0.162 root=age-ms<=115
	// quote age= 32ms spread=1 p-usable=0.873 action=eligible
	// quote age= 29ms spread=6 p-usable=0.184 action=refresh
	// quote age=165ms spread=1 p-usable=0.182 action=refresh
	// quote age=260ms spread=5 p-usable=0.147 action=refresh
	// quality audited=4 admitted=1 bad-admitted=0 usable-refreshed=1
}

// ExampleFit_executionAvailability compares a nonlinear availability challenger
// with a simple visible-volume rule on the same engineered three-second episodes.
// Scenario:
//   - X contains requested/visible quantity, spread in ticks, and snapshot age in ms.
//   - The positive class means the synthetic episode reached at least 99 of 100
//     USDT-equivalent units within three seconds; these are simulated available amounts.
//   - Unknown outcomes remain unscored and are not assigned the negative class.
//
// Process:
//   - Fit only the first 24 completed episodes, with explicit depth and shrinkage.
//   - Freeze the model, score six later probes, then join their independent outcomes.
//   - Compare a fixed 0.60 threshold with ratio<=1 and the historical event frequency.
//   - Report Brier on the same known cohort, admitted count, observed admitted quantity,
//     missed executable episodes and admitted-but-unknown outcomes.
//
// Notes: this is a demonstration of a shadow comparison, not verified market execution.
func ExampleFit_executionAvailability() {
	ctx := context.Background()
	x := []float64{
		0.42, 1, 12, 0.55, 2, 30, 0.82, 1, 24, 1.18, 1, 15,
		1.42, 1, 22, 0.65, 5, 140, 0.77, 4, 100, 1.35, 5, 120,
		0.32, 2, 16, 1.62, 2, 28, 1.48, 2, 42, 0.95, 2, 90,
		0.50, 6, 160, 1.73, 4, 110, 0.70, 3, 45, 1.22, 2, 20,
		1.05, 4, 105, 0.35, 1, 34, 1.91, 2, 14, 1.64, 1, 31,
		0.88, 5, 190, 0.58, 2, 75, 1.24, 3, 78, 1.80, 6, 155,
	}
	y := []uint8{1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0}
	plan := gbdt.Plan{Rounds: 8, Depth: 3, Bins: 8, MinLeaf: 2, LearnRate: 0.4, Lambda: 1, MinGain: 0, MaxCells: 256, MaxNodes: 120}
	fit, err := gbdt.FitRows(ctx, x, y, 3, plan)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	// Freeze a trivial probability competitor on the same training population.
	// A test-set frequency would leak outcome information and is not a valid forecast.
	var positives int
	for _, label := range y {
		positives += int(label)
	}
	frequency := float64(positives) / float64(len(y))
	// Neither the future quantities nor known flags are passed to the model.
	probes := []float64{1.30, 1, 20, 0.61, 5, 130, 0.49, 1, 25, 1.85, 4, 140, 1.50, 2, 35, 0.72, 2, 30}
	pred, err := gbdt.Predict(ctx, fit.Model, probes, 6)
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	// Separate maturity ledger; the last episode lost its observation stream.
	filled := []float64{100, 42, 100, 17, 99, 0}
	known := []bool{true, true, true, true, true, false}
	const cutoff = 0.60
	const target = 99.0
	const volumeRule = 1.0
	var gAdmit, vAdmit, gMiss, vMiss, unknown, scored int
	var gUnknown, vUnknown, gFailed, vFailed int
	var gQty, vQty, gBrier, vBrier, frequencyBrier float64
	for i, prob := range pred.Probability {
		gOK, vOK := prob >= cutoff, probes[3*i] <= volumeRule
		if gOK {
			gAdmit++
		}
		if vOK {
			vAdmit++
		}
		if !known[i] {
			unknown++
			// An unknown outcome still consumed a policy decision, but no scored label.
			if gOK {
				gUnknown++
			}
			if vOK {
				vUnknown++
			}
			fmt.Printf("probe=%d p=%.3f gbdt=%t volume=%t outcome=unknown\n", i+1, prob, gOK, vOK)
			continue
		}
		actual := 0.0
		if filled[i] >= target {
			actual = 1
		}
		base := 0.0
		if vOK {
			base = 1
		}
		gBrier += (prob - actual) * (prob - actual)
		vBrier += (base - actual) * (base - actual)
		frequencyBrier += (frequency - actual) * (frequency - actual)
		scored++
		if gOK {
			gQty += filled[i]
			if actual == 0 {
				gFailed++
			}
		} else if actual == 1 {
			gMiss++
		}
		if vOK {
			vQty += filled[i]
			if actual == 0 {
				vFailed++
			}
		} else if actual == 1 {
			vMiss++
		}
		fmt.Printf("probe=%d p=%.3f gbdt=%t volume=%t observed=%.0f\n", i+1, prob, gOK, vOK, filled[i])
	}
	fmt.Printf("cohort=%d unknown=%d brier(gbdt/volume)=%.3f/%.3f\n", scored, unknown, gBrier/float64(scored), vBrier/float64(scored))
	fmt.Printf("admitted(gbdt/volume)=%d/%d observed-qty=%.0f/%.0f missed=%d/%d\n", gAdmit, vAdmit, gQty, vQty, gMiss, vMiss)
	fmt.Printf("train-frequency=%.3f brier=%.3f failed-admissions=%d/%d unknown-admissions=%d/%d\n", frequency, frequencyBrier/float64(scored), gFailed, vFailed, gUnknown, vUnknown)
	// Output:
	// probe=1 p=0.903 gbdt=true volume=false observed=100
	// probe=2 p=0.096 gbdt=false volume=true observed=42
	// probe=3 p=0.945 gbdt=true volume=true observed=100
	// probe=4 p=0.076 gbdt=false volume=false observed=17
	// probe=5 p=0.820 gbdt=true volume=false observed=99
	// probe=6 p=0.945 gbdt=true volume=true outcome=unknown
	// cohort=5 unknown=1 brier(gbdt/volume)=0.012/0.600
	// admitted(gbdt/volume)=4/3 observed-qty=299/142 missed=0/2
	// train-frequency=0.542 brier=0.243 failed-admissions=0/1 unknown-admissions=1/1
}

// ExampleModel_Node_duplicateSensors audits deterministic feature selection in
// an industrial thermal-monitoring system with two redundant temperature feeds.
// Scenario:
//   - Both feeds provide the same Celsius value after a validated sensor join.
//   - The third feature is equipment utilization (%); labels indicate a completed alarm audit.
//   - Duplicate columns must not cause unstable selection during repeated model builds.
//
// Process:
//   - Train three stumps, inspect every node, and repeat the fit on unchanged data.
//   - Score two new records with the one-row probability facade.
//   - Reject a subsequent disagreement between the redundant sources upstream;
//     the fitted model cannot establish which sensor is truthful.
//
// Notes: this audit demonstrates deterministic tie resolution, not a causal sensor ranking.
func ExampleModel_Node_duplicateSensors() {
	ctx := context.Background()
	x := []float64{
		42, 42, 50, 44, 44, 82, 47, 47, 63, 49, 49, 91,
		53, 53, 47, 56, 56, 72, 58, 58, 60, 60, 60, 88,
		63, 63, 45, 66, 66, 75, 68, 68, 55, 71, 71, 92,
		74, 74, 48, 77, 77, 70, 80, 80, 58, 83, 83, 87,
	}
	y := []uint8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}
	plan := gbdt.Plan{Rounds: 3, Depth: 1, Bins: 4, MinLeaf: 3, LearnRate: 0.5, Lambda: 1, MaxCells: 96, MaxNodes: 9}
	fit, err := gbdt.FitRows(ctx, x, y, 3, plan)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	again, err := gbdt.FitRows(ctx, x, y, 3, plan)
	if err != nil {
		fmt.Println("repeat:", err)
		return
	}
	root, ok := fit.Model.Node(0, 0)
	other, present := again.Model.Node(0, 0)
	if !ok || !present {
		fmt.Println("missing root")
		return
	}
	// The detached model alone supplies the audit coordinates; diagnostic counts are
	// caller-owned and may have been discarded by the model-serving process.
	exactRepeat := root == other && slices.Equal(fit.Loss, again.Loss)
	var audited int
	for round := 0; round < fit.Model.RoundCount(); round++ {
		count, present := fit.Model.NodeCount(round)
		repeatCount, repeatPresent := again.Model.NodeCount(round)
		if !present || !repeatPresent || count != repeatCount {
			fmt.Println("tree count mismatch")
			return
		}
		for i := 0; i < count; i++ {
			a, aOK := fit.Model.Node(round, i)
			b, bOK := again.Model.Node(round, i)
			exactRepeat = exactRepeat && aOK && bOK && a == b
			audited++
		}
	}
	fmt.Printf("thermal root-channel=%d threshold=%.0fC exact-repeat=%t\n", root.Feature, root.Threshold, exactRepeat)
	for _, row := range [][]float64{{54, 54, 85}, {76, 76, 65}} {
		prob, err := fit.Model.PredictProbability(ctx, row)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		fmt.Printf("temperature=%.0fC utilization=%.0f%% p-alarm=%.3f\n", row[0], row[2], prob)
	}
	// A consumer-owned consistency rule prevents use of a mismatched sensor pair.
	// This tolerance is in physical Celsius units, not a tree gain tie tolerance.
	const maxSensorDelta = 2.0
	disagreement := []float64{54, 76, 85}
	fmt.Printf("thermal audited-nodes=%d schema=%d sensor-disagreement=%t\n", audited, fit.Model.FeatureCount(), math.Abs(disagreement[0]-disagreement[1]) > maxSensorDelta)
	// Output:
	// thermal root-channel=0 threshold=60C exact-repeat=true
	// temperature=54C utilization=85% p-alarm=0.176
	// temperature=76C utilization=65% p-alarm=0.824
	// thermal audited-nodes=9 schema=3 sensor-disagreement=true
}

// ExamplePredict_shiftedScale demonstrates a frozen service-saturation model
// under a substantial out-of-range queue depth and response-time shift.
// Scenario:
//   - Historical features are queue depth (requests) and measured response time (ms).
//   - Labels indicate whether a completed SLA interval breached its deadline.
//   - Extreme new workloads must not become new training thresholds implicitly.
//
// Process:
//   - Train three rounds on the historical scale, snapshot every public node and loss.
//   - Score two ordinary rows, then append a large and a maximum-finite stress row.
//   - Compare all public nodes, the loss trace, and the unchanged ordinary prefix.
//   - Keep a separate historical envelope to route extreme observations for review.
//
// Notes: a finite out-of-range value is legal for inference, not evidence of model calibration.
func ExamplePredict_shiftedScale() {
	ctx := context.Background()
	x := []float64{5, 18, 7, 25, 11, 30, 13, 32, 15, 45, 18, 40, 21, 52, 25, 60, 32, 75, 39, 82, 42, 110, 55, 130, 61, 150, 72, 190, 85, 220, 96, 250}
	y := []uint8{0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1}
	plan := gbdt.Plan{Rounds: 3, Depth: 2, Bins: 8, MinLeaf: 2, LearnRate: 0.5, Lambda: 1, MaxCells: 128, MaxNodes: 21}
	fit, err := gbdt.FitRows(ctx, x, y, 2, plan)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	// Snapshot every public node by value; loss is caller-owned and copied for the audit.
	// The model owns the structural coordinates, not the mutable diagnostic slice.
	var before []gbdt.Cut
	for r := 0; r < fit.Model.RoundCount(); r++ {
		n, present := fit.Model.NodeCount(r)
		if !present {
			fmt.Println("missing round")
			return
		}
		for j := 0; j < n; j++ {
			cut, ok := fit.Model.Node(r, j)
			if !ok {
				fmt.Println("missing node")
				return
			}
			before = append(before, cut)
		}
	}
	loss := slices.Clone(fit.Loss)
	ordinary := []float64{14, 35, 70, 180}
	first, err := fit.Model.Predict(ctx, ordinary, 2)
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	stress := append(slices.Clone(ordinary), 5000, 1200, math.MaxFloat64, math.MaxFloat64)
	second, err := fit.Model.Predict(ctx, stress, 4)
	if err != nil {
		fmt.Println("stress:", err)
		return
	}
	after := make([]gbdt.Cut, 0, len(before))
	for r := 0; r < fit.Model.RoundCount(); r++ {
		n, present := fit.Model.NodeCount(r)
		if !present {
			fmt.Println("missing round")
			return
		}
		for j := 0; j < n; j++ {
			cut, ok := fit.Model.Node(r, j)
			if !ok {
				fmt.Println("missing node")
				return
			}
			after = append(after, cut)
		}
	}
	fmt.Printf("sla ordinary=%.3f/%.3f stress=%.3f/%.3f\n", second.Probability[0], second.Probability[1], second.Probability[2], second.Probability[3])
	fmt.Printf("audited-nodes=%d frozen=%t prefix-identical=%t\n", len(before), slices.Equal(before, after) && slices.Equal(loss, fit.Loss), slices.Equal(first.Margin, second.Margin[:2]) && slices.Equal(first.Probability, second.Probability[:2]))
	// A caller-owned historical envelope identifies values beyond observed support.
	// GBDT correctly accepts finite extremes, but a saturated leaf is not evidence
	// that the probability remains calibrated at an unprecedented workload.
	const cols = 2
	low, high := [cols]float64{x[0], x[1]}, [cols]float64{x[0], x[1]}
	for i, v := range x {
		j := i % cols
		low[j], high[j] = min(low[j], v), max(high[j], v)
	}
	outside := 0
	for i := range second.Margin {
		row := stress[i*cols : (i+1)*cols]
		if row[0] < low[0] || row[0] > high[0] || row[1] < low[1] || row[1] > high[1] {
			outside++
		}
	}
	fmt.Printf("sla outside-training-envelope=%d/%d route=capacity-review\n", outside, len(second.Margin))
	// Output:
	// sla ordinary=0.160/0.786 stress=0.786/0.786
	// audited-nodes=15 frozen=true prefix-identical=true
	// sla outside-training-envelope=2/4 route=capacity-review
}

// ExampleFit_constantChannel demonstrates condition monitoring with a fixed
// operating-mode column alongside meaningful pump vibration and pressure readings.
// Scenario:
//   - All training cycles use mode 2; vibration is mm/s and discharge pressure is bar.
//   - The target is an independently completed maintenance inspection flag.
//   - The feature schema is retained even when a column is constant within this training cut.
//
// Process:
//   - Train four shallow trees and audit every internal node for constant-column exclusion.
//   - Score a healthy and a high-vibration pump, then vary the unused mode column.
//   - Keep the caller's admitted mode separate from the diagnostic score; a new
//     operating regime needs independent inspection evidence before deployment.
//
// Notes: unchanged scores under an unused column do not validate a new operating mode.
func ExampleFit_constantChannel() {
	ctx := context.Background()
	x := []float64{
		2, 1.2, 5.5, 2, 1.4, 5.1, 2, 1.8, 5.8, 2, 2.1, 4.9,
		2, 2.4, 5.4, 2, 2.7, 5.0, 2, 3.0, 5.3, 2, 3.2, 4.8,
		2, 3.8, 4.4, 2, 4.2, 4.3, 2, 4.6, 4.1, 2, 5.0, 4.7,
		2, 5.4, 3.9, 2, 6.1, 3.8, 2, 6.7, 4.0, 2, 7.2, 3.6,
	}
	y := []uint8{0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1}
	plan := gbdt.Plan{Rounds: 4, Depth: 2, Bins: 8, MinLeaf: 2, LearnRate: 0.5, Lambda: 1, MaxCells: 128, MaxNodes: 28}
	fit, err := gbdt.FitRows(ctx, x, y, 3, plan)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	var counts [3]int
	for r := 0; r < fit.Model.RoundCount(); r++ {
		n, present := fit.Model.NodeCount(r)
		if !present {
			fmt.Println("missing round")
			return
		}
		for j := 0; j < n; j++ {
			cut, ok := fit.Model.Node(r, j)
			if !ok {
				fmt.Println("missing node")
				return
			}
			if !cut.Leaf {
				counts[cut.Feature]++
			}
		}
	}
	pred, err := fit.Model.Predict(ctx, []float64{2, 1.7, 5.4, 2, 6.5, 3.9, 3, 6.5, 3.9}, 3)
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	fmt.Printf("pump splits mode=%d vibration=%d pressure=%d\n", counts[0], counts[1], counts[2])
	fmt.Printf("inspection-risk healthy=%.3f stressed=%.3f unused-mode-invariant=%t\n", pred.Probability[0], pred.Probability[1], pred.Margin[1] == pred.Margin[2])
	// The new mode is deliberately scored for the invariant audit only. It is not
	// admitted by the maintenance workflow because mode 3 has no training support.
	const inspectionThreshold = 0.70
	fmt.Printf("maintenance inspection=%t new-mode=manual-review\n", pred.Probability[1] >= inspectionThreshold)
	// Output:
	// pump splits mode=0 vibration=4 pressure=4
	// inspection-risk healthy=0.144 stressed=0.856 unused-mode-invariant=true
	// maintenance inspection=true new-mode=manual-review
}
