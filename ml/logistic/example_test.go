// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic_test demonstrates practical binary probability workflows.
// All observations are engineered, unit-labelled fixtures, not empirical claims about a market or service.
// AI-Hints: use only matured training labels and freeze the feature basis before held-out inference.
package logistic_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/lvlath/go/ml/logistic"
)

// ExampleFit_rarePaymentDisputes models a rare, confirmed payment dispute for an operations queue.
//
// Scenario:
//   - A payment provider has 16 matured transaction outcomes, including one chargeback.
//   - Features available at authorization are a normalized failed-authentication count and amount ratio.
//   - An analyst must rank new transactions for review without treating a prediction as proof of fraud.
//
// Process:
//   - Fit an explicit slope penalty and one balanced pseudo-observation.
//   - Compare a routine authorization with a stressed authorization in the same feature basis.
//   - Apply an illustrative review threshold outside the model and retain the rare-event diagnostic.
//
// Use case: a bounded manual-review queue, not a real fraud or credit approval policy.
// Complexity: O(E*n*d+I*m*d+n*d) ordinary fit time; O(d) per held-out prediction.
func ExampleFit_rarePaymentDisputes() {
	// Row units: failed-authentication count / 4, amount / usual amount minus one.
	// These are fixed pre-authorization transformations, not statistics learned from future outcomes.
	x := []float64{
		0, -0.60, 0.25, -0.15, 0, 0.20, 0.50, -0.25,
		0, 0.75, 0.25, 0.10, 0.75, 0.40, 0, -0.35,
		0.50, 0.65, 0.25, 0.30, 0, -0.40, 1.00, 1.80,
		0.25, -0.20, 0.50, 0.15, 0.75, 0.85, 0, 0.05,
	}
	y := []uint8{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}
	ctx := context.Background()
	fit, err := logistic.Fit(ctx, logistic.Data{Rows: len(y), Cols: 2, X: x, Y: y},
		logistic.Plan{L2: 0.08, BalancedPriorMass: 1})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	fmt.Printf("disputes=%d/%d single_class=%t converged=%t\n", fit.Positives, fit.Rows, fit.SingleClass, fit.GradientInf <= 1e-8)
	// The review threshold is a caller policy, deliberately fixed before inspecting these predictions.
	const reviewThreshold = 0.15
	for _, request := range []struct {
		name string
		row  []float64
	}{
		{"routine", []float64{0, -0.20}},
		{"stressed", []float64{1.25, 2.00}},
	} {
		prediction, err := fit.Model.Predict(ctx, request.row)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		fmt.Printf("%s logit=%.3f probability=%.3f review=%t\n", request.name, prediction.Logit, prediction.Probability, prediction.Probability >= reviewThreshold)
	}
	// Output:
	// disputes=1/16 single_class=false converged=true
	// routine logit=-2.848 probability=0.055 review=false
	// stressed logit=-0.752 probability=0.320 review=true
}

// ExampleFit_zeroFillWeek demonstrates explicit anchoring when an execution study has no successes.
//
// Scenario:
//   - Fourteen completed liquidity probes attempted to collect a requested notional within three seconds.
//   - None reached its target; unavailable or interrupted outcomes have already been excluded.
//   - The system needs a finite diagnostic probability, not a hidden 0.5 substitute.
//
// Process:
//   - First demonstrate why a no-prior fit is inadmissible for this one-class sample.
//   - Select a balanced prior of one equivalent observation and preserve SingleClass.
//   - Inspect the detached intercept and predict in the unchanged centered feature basis.
//
// Use case: retain a transparent research artifact; do not promote it to an execution decision.
// The engineered feature columns are exactly centered, so the analytical zero-slope optimum is visible.
func ExampleFit_zeroFillWeek() {
	// Columns represent centered visible depth ratio and centered spread in normalized tick units.
	x := []float64{
		-1.5, 0.5, -1.0, -0.5, -0.75, 1.0, -0.5, 0.25,
		-0.25, -0.75, -0.125, 0.125, -0.0625, -0.25,
		1.5, -0.5, 1.0, 0.5, 0.75, -1.0, 0.5, -0.25,
		0.25, 0.75, 0.125, -0.125, 0.0625, 0.25,
	}
	y := make([]uint8, 14)
	data := logistic.Data{Rows: len(y), Cols: 2, X: x, Y: y}
	ctx := context.Background()
	// An unanchored intercept has no finite minimum; preserve that explicit refusal.
	unanchored, err := logistic.FitL2(ctx, data, 0.05)
	fmt.Printf("unanchored_rejected=%t\n", unanchored.IsNil() && errors.Is(err, logistic.ErrSingleClass))
	fit, err := logistic.Fit(ctx, data, logistic.Plan{L2: 0.05, BalancedPriorMass: 1})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	coefficients, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	prediction, err := fit.Model.Predict(ctx, []float64{0.5, -0.25})
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	fmt.Printf("fills=%d/%d single_class=%t separated=%t evaluations=%d\n", fit.Positives, fit.Rows, fit.SingleClass, fit.StrictlySeparatedAtFit, fit.Evaluations)
	fmt.Printf("intercept=%.4f slopes_zero=%t probability=%.4f\n", coefficients[0], coefficients[1] == 0 && coefficients[2] == 0, prediction.Probability)
	// Output:
	// unanchored_rejected=true
	// fills=0/14 single_class=true separated=false evaluations=1
	// intercept=-3.3673 slopes_zero=true probability=0.0333
}

// ExampleFitL2_coolingOverload demonstrates finite regularized slopes on separable equipment data.
//
// Scenario:
//   - An industrial cooling controller has fourteen completed thermal-load episodes.
//   - Two features capture load relative to rated capacity and normalized temperature rise.
//   - An episode is positive if the confirmed thermal protection threshold was exceeded later.
//
// Process:
//   - Fit with both classes and an explicit no-prior policy.
//   - Inspect strict training separation and finite regularized coefficients.
//   - Predict two new operating points for an inspection queue, not an automatic safety interlock.
//
// Use case: diagnostics and prioritization while the hardware safety controller remains independent.
func ExampleFitL2_coolingOverload() {
	// Feature order: (load fraction-0.8)/0.2, temperature rise / 5 degrees Celsius.
	x := []float64{
		-1.5, -0.8, -1.2, -0.4, -0.9, -0.6, -0.8, 0.1,
		-0.6, -0.2, -0.4, -0.5, -0.25, -0.1,
		0.25, 0.1, 0.4, 0.5, 0.6, 0.2, 0.8, -0.1,
		0.9, 0.6, 1.2, 0.4, 1.5, 0.8,
	}
	y := []uint8{0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1}
	ctx := context.Background()
	fit, err := logistic.FitL2(ctx, logistic.Data{Rows: len(y), Cols: 2, X: x, Y: y}, 0.10)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	w, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	fmt.Printf("episodes=%d separated=%t max_abs_logit=%.3f slopes=(%.3f,%.3f)\n", fit.Rows, fit.StrictlySeparatedAtFit, fit.MaxAbsLogit, w[1], w[2])
	for _, point := range []struct {
		name string
		row  []float64
	}{
		{"normal", []float64{-1, -0.2}},
		{"high-load", []float64{1.3, 0.6}},
	} {
		p, err := fit.Model.PredictProbability(ctx, point.row)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		fmt.Printf("%s overload_probability=%.3f\n", point.name, p)
	}
	// Output:
	// episodes=14 separated=true max_abs_logit=2.601 slopes=(1.413,0.602)
	// normal overload_probability=0.177
	// high-load overload_probability=0.900
}

// ExampleModel_Predict_frozenDispatchScale transfers a training-only population scale to later dispatches.
//
// Scenario:
//   - Sixteen warehouse shifts have matured next-hour missed-dispatch labels.
//   - Predictors are queued orders, median staging minutes, and an initially constant scanner count.
//   - Future shifts can have larger queues and a new scanner, neither of which may refit the scale.
//
// Process:
//   - Estimate population moments on training rows and freeze them.
//   - Apply the explicit application policy: zero columns with scale<=1e-12, clip to [-5,5].
//   - Fit logistic on transformed training rows and transfer the same transformation to later rows.
//   - Modify a future suffix and show that the earlier prediction and model coefficients are unchanged.
//
// Use case: staff allocation diagnostics without leaking future congestion into historical parameters.
// Notes: this deliberately small caller-side adapter illustrates legacy scaling; the logistic package does not fit it.
func ExampleModel_Predict_frozenDispatchScale() {
	// Each raw row is one historical shift, in order count, minutes and scanner count units.
	raw := [][3]float64{
		{72, 6, 4}, {95, 9, 4}, {120, 11, 4}, {155, 18, 4},
		{82, 8, 4}, {142, 14, 4}, {108, 10, 4}, {190, 21, 4},
		{78, 7, 4}, {165, 16, 4}, {132, 12, 4}, {205, 25, 4},
		{99, 9, 4}, {176, 19, 4}, {115, 13, 4}, {150, 15, 4},
	}
	y := []uint8{0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}
	// Learn the transformation on training rows only, using the population denominator.
	var center, scale [3]float64
	for _, row := range raw {
		for j, v := range row {
			center[j] += v / float64(len(raw))
		}
	}
	for _, row := range raw {
		for j, v := range row {
			delta := v - center[j]
			scale[j] += delta * delta / float64(len(raw))
		}
	}
	for j := range scale {
		scale[j] = math.Sqrt(scale[j])
	}
	// Copy each row to the prepared feature basis; constant columns remain zero even on a novel scanner count.
	transform := func(row [3]float64) [3]float64 {
		var prepared [3]float64
		for j, v := range row {
			prepared[j] = legacyFeature(v, center[j], scale[j])
		}
		return prepared
	}
	x := make([]float64, 0, len(raw)*3)
	for _, row := range raw {
		prepared := transform(row)
		x = append(x, prepared[:]...)
	}
	ctx := context.Background()
	fit, err := logistic.Fit(ctx, logistic.Data{Rows: len(y), Cols: 3, X: x, Y: y}, logistic.Plan{L2: 0.15, BalancedPriorMass: 1})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	before, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	future := [][3]float64{{140, 12, 6}, {900, 48, 8}}
	first := transform(future[0])
	firstPrediction, err := fit.Model.Predict(ctx, first[:])
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	second := transform(future[1])
	secondPrediction, err := fit.Model.Predict(ctx, second[:])
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	// Change only a later, unconsumed raw row and repeat the first prediction with frozen parameters.
	future[1] = [3]float64{2000, 90, 12}
	firstAgain := transform(future[0])
	repeated, err := fit.Model.Predict(ctx, firstAgain[:])
	if err != nil {
		fmt.Println("predict:", err)
		return
	}
	after, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	fmt.Printf("training=%d scanner_scale=%.0f frozen_scanner_feature=%.0f\n", fit.Rows, scale[2], first[2])
	fmt.Printf("shift_17 probability=%.3f shift_18 probability=%.6f logit=%.3f clipped_queue=%.0f\n", firstPrediction.Probability, secondPrediction.Probability, secondPrediction.Logit, second[0])
	fmt.Printf("future_suffix_invariant=%t weights_unchanged=%t\n", *repeated == *firstPrediction, slices.Equal(before, after))
	// Output:
	// training=16 scanner_scale=0 frozen_scanner_feature=0
	// shift_17 probability=0.433 shift_18 probability=0.999700 logit=8.112 clipped_queue=5
	// future_suffix_invariant=true weights_unchanged=true
}

// ExampleModel_Predict_parallelServiceRegions demonstrates concurrent inference from one immutable fit.
//
// Scenario:
//   - A service team has sixteen finalized traffic windows and subsequent SLO breach labels.
//   - Four regions request one probability each using normalized load and retry-rate features.
//   - The operations report must be ordered by region identity, not goroutine completion order.
//
// Process:
//   - Fit once, keep its immutable model, and allocate one result/error slot per region.
//   - Predict concurrently, then join and consume the results in request order.
//   - Apply a caller-owned escalation threshold and compare a fresh coefficient snapshot with the original.
//
// Complexity: O(k*d) total prediction work, O(k) output slots; no shared mutable model workspace.
func ExampleModel_Predict_parallelServiceRegions() {
	// Feature order: normalized CPU saturation and normalized retry pressure, both known before the next window.
	x := []float64{
		-1.3, -0.8, -0.9, -0.4, -0.5, -0.7, 0.4, 0.5,
		-0.1, 0.1, 0.7, 0.8, 0.2, -0.3, 1.0, 1.2,
		-1.0, 0.2, 0.6, -0.1, -0.4, 0.5, 1.3, 0.9,
		-0.8, -0.2, 0.8, 0.4, 0.3, 0.7, -0.2, -0.5,
	}
	y := []uint8{0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0}
	ctx := context.Background()
	fit, err := logistic.Fit(ctx, logistic.Data{Rows: len(y), Cols: 2, X: x, Y: y}, logistic.Plan{L2: 0.12, BalancedPriorMass: 1})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	before, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	requests := []struct {
		name string
		row  []float64
	}{
		{"east", []float64{0.9, 0.7}},
		{"north", []float64{-0.5, 0.1}},
		{"south", []float64{0.2, 0.9}},
		{"west", []float64{-0.8, -0.5}},
	}
	type outcome struct {
		prediction *logistic.PredictionResult
		err        error
	}
	outcomes := make([]outcome, len(requests))
	var wg sync.WaitGroup
	for i := range requests {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			// Each worker owns its output slot; all share only the immutable fitted predictor.
			outcomes[index].prediction, outcomes[index].err = fit.Model.Predict(ctx, requests[index].row)
		}(i)
	}
	wg.Wait()
	// Emit the stable request order and handle worker failures on the caller goroutine.
	const escalationThreshold = 0.6
	for i, outcome := range outcomes {
		if outcome.err != nil {
			fmt.Println("predict:", outcome.err)
			return
		}
		p := outcome.prediction.Probability
		fmt.Printf("%s breach_probability=%.3f escalate=%t\n", requests[i].name, p, p >= escalationThreshold)
	}
	after, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	fmt.Printf("regions=%d training_rows=%d weights_unchanged=%t\n", len(requests), fit.Rows, slices.Equal(before, after))
	// Output:
	// east breach_probability=0.728 escalate=true
	// north breach_probability=0.328 escalate=false
	// south breach_probability=0.657 escalate=true
	// west breach_probability=0.173 escalate=false
	// regions=4 training_rows=16 weights_unchanged=true
}

// ExampleFit_maturedExecutionHoldout audits a three-second displayed-liquidity target.
// It contrasts a frozen logistic ranking with a training-frequency baseline on the
// same later, fully observed episodes, without treating modeled fills as executions.
//
// Scenario:
//   - An execution research team studies whether a fixed 100-unit quote notional can
//     be collected within three seconds under one fixed observation policy.
//   - The training cutoff is 100 logical seconds; twenty probes have mature outcomes,
//     while two recent probes have no admissible label at that cutoff.
//   - Features are visible depth / requested notional - 1 and spread in ticks / 4.
//     These transformations are fixed in advance; the label is not an input feature.
//   - Eight subsequent probes form a separate evaluation cohort. These are engineered
//     research observations, not exchange logs or confirmed order executions.
//
// Process:
//   - Admit training labels by availability and exclude immature episodes completely.
//   - Fit with a=1 and L2=0.05; preserve the training frequency as a baseline.
//   - Freeze probabilities before reading the later labels; compare paired Brier losses.
//   - Count decisions at a predeclared 0.60 threshold and verify model ownership.
//
// Use case: a shadow-mode ranking audit before a separate calibration experiment.
// Neither a lower Brier loss nor a threshold crossing authorizes sending an order.
// Complexity: O(E*n*d+I*m*d+n*d) ordinary fitting plus O(h*d) holdout inference.
// AI-Hints: never turn an unknown fill into label zero, use the holdout frequency as
// a forecasting baseline, or refit the model on the evaluation window.
func ExampleFit_maturedExecutionHoldout() {
	// Availability is distinct from the decision time; the three-second horizon is fixed.
	type episode struct {
		decision, known int
		depth, spread   float64 // Observed notional and spread in ticks at decision time.
		filled          uint8   // Observed success; ignored until known <= the cutoff.
	}
	const fitCut, scoreCut = 100, 160
	const notional, spreadUnit, threshold = 100.0, 4.0, 0.60
	training := []episode{
		{1, 4, 62, 5, 0}, {5, 8, 88, 3, 0}, {9, 12, 110, 2, 1}, {13, 16, 146, 1, 1},
		{17, 20, 76, 6, 0}, {21, 24, 120, 4, 0}, {25, 28, 160, 2, 1}, {29, 32, 94, 5, 0},
		{33, 36, 112, 1, 1}, {37, 40, 137, 3, 1}, {41, 44, 58, 4, 0}, {45, 48, 85, 2, 1},
		{49, 52, 171, 2, 1}, {53, 56, 104, 6, 0}, {57, 60, 92, 4, 0}, {61, 64, 149, 1, 1},
		{65, 68, 69, 3, 0}, {69, 72, 131, 2, 1}, {73, 76, 118, 5, 0}, {77, 80, 156, 3, 1},
		{97, 103, 180, 1, 1}, {99, 105, 55, 6, 0},
	}
	holdout := []episode{
		{110, 113, 70, 5, 0}, {115, 118, 143, 2, 1}, {120, 123, 99, 4, 0}, {125, 128, 163, 1, 1},
		{130, 133, 117, 3, 1}, {135, 138, 84, 6, 0}, {140, 143, 152, 4, 0}, {145, 148, 132, 2, 1},
	}
	// Keep the feature order and physical units identical in both windows.
	features := func(e episode) [2]float64 {
		return [2]float64{e.depth/notional - 1, e.spread / spreadUnit}
	}
	x := make([]float64, 0, 2*len(training))
	y := make([]uint8, 0, len(training))
	positives := 0
	for _, e := range training {
		// Availability, not decision time alone, determines label admission.
		if e.decision >= fitCut || e.known > fitCut {
			continue
		}
		row := features(e)
		x = append(x, row[:]...)
		y = append(y, e.filled)
		positives += int(e.filled)
	}
	ctx := context.Background()
	fit, err := logistic.Fit(ctx, logistic.Data{Rows: len(y), Cols: 2, X: x, Y: y}, logistic.Plan{L2: 0.05, BalancedPriorMass: 1})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	before, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	baseline := float64(positives) / float64(len(y))
	// Publish the complete forecast vector without consulting any held-out outcomes.
	probabilities := make([]float64, len(holdout))
	for i, e := range holdout {
		row := features(e)
		probabilities[i], err = fit.Model.PredictProbability(ctx, row[:])
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
	}
	// A later scoring pass uses exactly the same admitted rows for both forecasts.
	var modelLoss, baselineLoss float64
	var scored, selected, hits int
	for i, e := range holdout {
		if e.decision < fitCut || e.known > scoreCut {
			continue
		}
		p := probabilities[i]
		target := float64(e.filled)
		modelLoss += (p - target) * (p - target)
		baselineLoss += (baseline - target) * (baseline - target)
		scored++
		if p >= threshold {
			selected++
			hits += int(e.filled)
		}
	}
	// All held-out episodes are mature in this fixture; refuse an empty or incomplete audit.
	if scored != len(holdout) || scored == 0 {
		fmt.Println("incomplete score cohort")
		return
	}
	after, err := fit.Model.Coefficients()
	if err != nil {
		fmt.Println("coefficients:", err)
		return
	}
	fmt.Printf("train=%d/%d pending=%d baseline=%.3f single_class=%t\n", fit.Positives, fit.Rows, len(training)-fit.Rows, baseline, fit.SingleClass)
	fmt.Printf("holdout=%d brier_model=%.6f brier_baseline=%.6f\n", scored, modelLoss/float64(scored), baselineLoss/float64(scored))
	fmt.Printf("threshold=%.2f selected=%d observed_hits=%d weights_unchanged=%t\n", threshold, selected, hits, slices.Equal(before, after))
	// Output:
	// train=10/20 pending=2 baseline=0.500 single_class=false
	// holdout=8 brier_model=0.121667 brier_baseline=0.250000
	// threshold=0.60 selected=3 observed_hits=3 weights_unchanged=true
}
