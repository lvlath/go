// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test demonstrates operational binary forecast audits.
// Fixtures are engineered, reproducible records with explicit horizons and frozen predictions;
// they are not historical measurements or evidence of deployment readiness.
package forecastscore_test

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// ExampleScoreBinary_manufacturingQuality audits defect forecasts before changing inspection staffing.
// Scenario:
//   - A vision classifier and a legacy sensor rule issue probabilities before end-of-line inspection.
//   - Each record represents one separately identified lot, with a mature binary reject label.
//   - Quality engineers need to distinguish a better squared score from systematic underestimation
//     in the highest-risk confidence band.
//
// Implementation:
//   - Stage 1: Join 16 frozen forecast pairs with their independent inspection outcomes.
//   - Stage 2: Compare both forecasts on four equal-width reliability intervals.
//   - Stage 3: Inspect actual counts, high-risk calibration gaps and paired gain before review.
//
// Complexity: O(n+b) fixed-width time, O(n+b) output plus O(b) wide sums.
// AI-Hints: calibration estimates from a few lots are descriptive, not proof of a safety limit.
func ExampleScoreBinary_manufacturingQuality() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	// Each row records a candidate, a legacy probability and a completed inspection outcome.
	// The values are illustrative engineering data, not observations from an identified factory.
	rows := []forecastscore.BinaryRow{
		row(.04, .15, false), row(.08, .20, false),
		row(.12, .25, false), row(.20, .30, false),
		row(.26, .30, false), row(.30, .35, true),
		row(.35, .40, false), row(.40, .45, false),
		row(.51, .50, true), row(.60, .55, true),
		row(.65, .55, false), row(.70, .60, true),
		row(.76, .60, true), row(.80, .60, true),
		row(.85, .65, true), row(.90, .70, true),
	}
	// Freeze the calibration partition before evaluating the two models.
	const bins = 4
	result, err := forecastscore.ScoreBinary(context.Background(), rows, bins)
	if err != nil {
		fmt.Println("score:", err)
		return
	}
	// Print the exposure denominator alongside model-level evidence.
	fmt.Printf("lots=%d paired=%d observed=%.3f\n", result.Rows, result.Paired, result.Observed)
	fmt.Printf("brier candidate=%.4f legacy=%.4f gain=%+.4f\n", result.Model.Brier, result.Baseline.Brier, result.Gain)
	fmt.Printf("ece candidate=%.4f legacy=%.4f\n", result.Model.ECE, result.Baseline.ECE)
	// Audit each occupied candidate interval, retaining counts for small-sample interpretation.
	for j, bin := range result.Model.Bins {
		if bin.Defined {
			fmt.Printf("band=%d lots=%d rejects=%d predicted=%.3f observed=%.3f\n", j, bin.Count, bin.Events, bin.Mean, bin.Observed)
		}
	}
	// A caller-owned review trigger, not an automatic calibration or deployment rule.
	high := result.Model.Bins[bins-1]
	if high.Defined && high.Observed-high.Mean > .1 {
		fmt.Println("review=high-risk band underpredicts defects; retain inspection controls")
	}
	// Output:
	// lots=16 paired=16 observed=0.500
	// brier candidate=0.1216 legacy=0.1586 gain=+0.0370
	// ece candidate=0.1237 legacy=0.2281
	// band=0 lots=4 rejects=0 predicted=0.110 observed=0.000
	// band=1 lots=4 rejects=1 predicted=0.328 observed=0.250
	// band=2 lots=4 rejects=3 predicted=0.615 observed=0.750
	// band=3 lots=4 rejects=4 predicted=0.828 observed=1.000
	// review=high-risk band underpredicts defects; retain inspection controls
}

// ExampleScoreBinary_rareEquipmentFailure distinguishes a low rare-event Brier from useful risk ranking.
// Scenario:
//   - Maintenance evaluates a next-shift failure predictor on 40 monitored pump shifts.
//   - The earlier maintenance period recorded 2 failures in 100 shifts; this rate is frozen.
//   - A zero forecast is a stress comparator, not an acceptable alarm policy.
//
// Implementation:
//   - Stage 1: Record the same candidate probabilities and later failure labels for both comparisons.
//   - Stage 2: Score against the frozen historical rate and separately against zero.
//   - Stage 3: Report mean confidence, prevalence, losses and a simple predeclared alarm-budget check.
//
// Complexity: two O(n+b) calls with O(n+b) detached results.
// AI-Hints: a constant zero forecast has no ranking ability; never use test frequency as a fitted baseline.
func ExampleScoreBinary_rareEquipmentFailure() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	const historicalRate = 2.0 / 100
	const alertThreshold = .15
	// Forty pre-issued next-shift probabilities and one later confirmed failure.
	probabilities := []float64{
		.09, .12, .11, .18, .10, .14, .16, .12, .08, .10,
		.17, .11, .13, .15, .10, .09, .12, .16, .14, .11,
		.10, .13, .18, .11, .12, .15, .09, .14, .10, .13,
		.16, .12, .10, .15, .11, .17, .13, .09, .14, .12,
	}
	const failedShift = 20
	rows := make([]forecastscore.BinaryRow, len(probabilities))
	zeroRows := make([]forecastscore.BinaryRow, len(probabilities))
	alerts, caught := 0, 0
	for i, p := range probabilities {
		// The outcome is supplied only after the recorded shift has ended.
		event := i == failedShift
		rows[i] = row(p, historicalRate, event)
		zeroRows[i] = row(p, 0, event)
		// Check a caller-defined threshold fixed before test, outside the scoring package.
		if p >= alertThreshold {
			alerts++
			if event {
				caught++
			}
		}
	}
	ctx := context.Background()
	historical, err := forecastscore.ScoreBinary(ctx, rows, 10)
	if err != nil {
		fmt.Println("historical:", err)
		return
	}
	stress, err := forecastscore.ScoreBinary(ctx, zeroRows, 10)
	if err != nil {
		fmt.Println("stress:", err)
		return
	}
	// Equal counts alone cannot prove that both comparators saw the same shifts.
	if !slices.Equal(historical.Included, stress.Included) {
		fmt.Println("review: comparator cohort changed")
		return
	}
	fmt.Printf("shifts=%d events=%d predicted=%.4f observed=%.4f\n", historical.Paired, historical.Events, historical.Model.Mean, historical.Observed)
	fmt.Printf("brier candidate=%.5f historical=%.5f zero=%.5f\n", historical.Model.Brier, historical.Baseline.Brier, stress.Baseline.Brier)
	fmt.Printf("gain historical=%+.5f zero=%+.5f\n", historical.Gain, stress.Gain)
	fmt.Printf("alerts=%d caught=%d/%d; investigate ranking and calibration\n", alerts, caught, historical.Events)
	// Output:
	// shifts=40 events=1 predicted=0.1255 observed=0.0250
	// brier candidate=0.03646 historical=0.02440 zero=0.02500
	// gain historical=-0.01207 zero=-0.01146
	// alerts=10 caught=0/1; investigate ranking and calibration
}

// ExampleScoreBinary_paymentReviewCoverage shows why a good score on incomplete records is insufficient.
// Scenario:
//   - Candidate and legacy fraud models score the same payment authorizations before chargeback maturity.
//   - Different outages hide predictions; some labels are not mature at the audit cutoff.
//   - Risk review requires at least 75% paired coverage before accepting comparative evidence.
//
// Implementation:
//   - Stage 1: Preserve authorization IDs and all independent availability flags.
//   - Stage 2: Score the full scheduled grid, including missing rows with invalid placeholders.
//   - Stage 3: Audit mask intersections and excluded source IDs, replay a zero reference
//     without widening the common cohort, and apply the caller's coverage gate.
//
// Complexity: two O(n+b) calls, O(n) stress input copy and O(n+b) output per call.
// AI-Hints: do not fill missing model output with zero, or unresolved chargebacks with false labels.
func ExampleScoreBinary_paymentReviewCoverage() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	// Model probabilities, baseline probabilities and outcomes were joined by authorization ID.
	rows := []forecastscore.BinaryRow{
		row(.05, .10, false), row(.10, .15, false), row(.80, .50, true), row(.25, .20, false),
		row(.05, .10, false), row(.70, .40, true), row(.20, .30, false), row(.35, .40, false),
		row(.55, .45, true), row(.08, .20, false),
		{Model: math.NaN(), Baseline: .25, BaselineValid: true, EventValid: true},
		{Model: .6, Baseline: math.NaN(), ModelValid: true, EventValid: true, Event: true},
		{Model: .4, Baseline: .35, ModelValid: true, BaselineValid: true},
		{Model: math.NaN(), Baseline: math.Inf(1), EventValid: true, Event: true},
		{Model: .2, Baseline: math.NaN(), ModelValid: true},
		{Model: math.NaN(), Baseline: .3, BaselineValid: true},
	}
	result, err := forecastscore.ScoreBinary(context.Background(), rows, 5)
	if err != nil {
		fmt.Println("score:", err)
		return
	}
	fmt.Printf("scheduled=%d model=%d baseline=%d mature=%d\n", result.Rows, result.Models, result.Baselines, result.Targets)
	fmt.Printf("model+mature=%d baseline+mature=%d paired=%d events=%d\n", result.ModelTargets, result.BaselineTargets, result.Paired, result.Events)
	fmt.Printf("gain=%+.4f model-ece=%.4f baseline-ece=%.4f\n", result.Gain, result.Model.ECE, result.Baseline.ECE)
	// Preserve the original authorization identity when reporting missing evidence.
	const firstAuthorization = 73001
	missing := make([]int, 0, result.Rows-result.Paired)
	for i, included := range result.Included {
		if !included {
			missing = append(missing, firstAuthorization+i)
		}
	}
	fmt.Printf("excluded authorizations=%v\n", missing)
	// A stress replay must retain the reference's original availability. Filling the
	// missing baseline on authorization 73012 would otherwise admit another fraud label.
	stressRows := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range stressRows {
		if stressRows[i].BaselineValid {
			stressRows[i].Baseline = 0
		}
	}
	stress, err := forecastscore.ScoreBinary(context.Background(), stressRows, 5)
	if err != nil {
		fmt.Println("stress:", err)
		return
	}
	if !slices.Equal(result.Included, stress.Included) {
		fmt.Println("review: comparator cohort changed")
		return
	}
	fmt.Printf("zero-stress paired=%d brier=%.4f gain=%+.4f\n", stress.Paired, stress.Baseline.Brier, stress.Gain)
	// This example's explicit 75% gate uses integer counts, not rounded coverage.
	if result.Paired*4 < result.Rows*3 {
		fmt.Println("review=hold; common coverage below 75%")
	}
	// Output:
	// scheduled=16 model=13 baseline=13 mature=13
	// model+mature=11 baseline+mature=11 paired=10 events=3
	// gain=+0.0706 model-ece=0.2030 baseline-ece=0.2300
	// excluded authorizations=[73011 73012 73013 73014 73015 73016]
	// zero-stress paired=10 brier=0.3000 gain=+0.2421
	// review=hold; common coverage below 75%
}

// ExampleScoreBinary_equalECEDifferentSkill demonstrates why zero grouped ECE cannot select a model.
// Scenario:
//   - A battery quality audit uses an engineered 16-unit acceptance fixture with balanced outcomes.
//   - A coarse model resolves some units and leaves others at 0.5; a reference predicts 0.5 for all.
//   - A separate perfect oracle is an explanatory lower bound only, not an eligible live forecast.
//
// Implementation:
//   - Stage 1: Construct four repetitions of the same exact dyadic witness.
//   - Stage 2: Evaluate coarse versus constant and retrospective oracle versus constant.
//   - Stage 3: Compare Brier and ECE alongside different bin occupancies.
//
// Complexity: O(n+b) per call, with two bins per report.
// AI-Hints: the oracle uses outcomes deliberately and must never enter a held-out model competition.
func ExampleScoreBinary_equalECEDifferentSkill() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	coarse := []float64{0, .5, .5, 1}
	outcomes := []bool{false, true, false, true}
	const repetitions = 4
	rows := make([]forecastscore.BinaryRow, 0, repetitions*len(coarse))
	perfect := make([]forecastscore.BinaryRow, 0, cap(rows))
	for unit := 0; unit < repetitions; unit++ {
		for i, p := range coarse {
			y := outcomes[i]
			rows = append(rows, row(p, .5, y))
			// This intentionally retrospective witness is only a mathematical lower bound.
			q := 0.0
			if y {
				q = 1
			}
			perfect = append(perfect, row(q, .5, y))
		}
	}
	ctx := context.Background()
	r, err := forecastscore.ScoreBinary(ctx, rows, 2)
	if err != nil {
		fmt.Println("coarse:", err)
		return
	}
	lower, err := forecastscore.ScoreBinary(ctx, perfect, 2)
	if err != nil {
		fmt.Println("oracle:", err)
		return
	}
	fmt.Printf("units=%d prevalence=%.3f\n", r.Paired, r.Observed)
	fmt.Printf("brier oracle=%.3f coarse=%.3f constant=%.3f\n", lower.Model.Brier, r.Model.Brier, r.Baseline.Brier)
	fmt.Printf("ece oracle=%.3f coarse=%.3f constant=%.3f\n", lower.Model.ECE, r.Model.ECE, r.Baseline.ECE)
	fmt.Printf("coarse bins=%d/%d constant bins=%d/%d gain=%.3f\n", r.Model.Bins[0].Count, r.Model.Bins[1].Count, r.Baseline.Bins[0].Count, r.Baseline.Bins[1].Count, r.Gain)
	// Output:
	// units=16 prevalence=0.500
	// brier oracle=0.000 coarse=0.125 constant=0.250
	// ece oracle=0.000 coarse=0.000 constant=0.000
	// coarse bins=4/12 constant bins=0/16 gain=0.125
}

// ExampleScoreBinary_frozenServiceReference compares a service-level breach predictor to a past-period rate.
// Scenario:
//   - An SRE team evaluates next-hour SLA breach probabilities for 24 service-hour opportunities.
//   - The previous week recorded 15 breaches across 120 eligible windows; freeze that frequency.
//   - The held-out service-hour forecasts were recorded before their breach outcomes matured.
//
// Implementation:
//   - Stage 1: Join the fixed predictions and mature labels without learning from test outcomes.
//   - Stage 2: Compare against the frozen rate and a separate zero stress forecast on identical rows.
//   - Stage 3: Inspect independent ECE and Brier gain; retain the result for further blockwise review.
//
// Complexity: O(n+b) time per call; O(n+b) output, exact private accumulators.
// AI-Hints: service-hour outcomes can be dependent; positive gain is not statistical significance.
func ExampleScoreBinary_frozenServiceReference() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	const priorBreaches, priorWindows = 15, 120
	const frozen = float64(priorBreaches) / float64(priorWindows)
	// Each record is one engineered, time-aligned service-hour audit outcome.
	rows := []forecastscore.BinaryRow{
		row(.04, frozen, false), row(.06, frozen, false), row(.08, frozen, false), row(.64, frozen, true),
		row(.10, frozen, false), row(.07, frozen, false), row(.12, frozen, false), row(.14, frozen, false),
		row(.72, frozen, true), row(.05, frozen, false), row(.08, frozen, false), row(.11, frozen, false),
		row(.18, frozen, false), row(.09, frozen, false), row(.60, frozen, true), row(.05, frozen, false),
		row(.12, frozen, false), row(.16, frozen, false), row(.08, frozen, false), row(.76, frozen, true),
		row(.10, frozen, false), row(.14, frozen, false), row(.07, frozen, false), row(.09, frozen, false),
	}
	ctx := context.Background()
	historical, err := forecastscore.ScoreBinary(ctx, rows, 5)
	if err != nil {
		fmt.Println("historical:", err)
		return
	}
	// Copy rows and alter only the explicitly supplied reference; leave candidate and masks intact.
	zeroRows := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range zeroRows {
		// Retain the availability flag even when substituting a known stress probability.
		if zeroRows[i].BaselineValid {
			zeroRows[i].Baseline = 0
		}
	}
	stress, err := forecastscore.ScoreBinary(ctx, zeroRows, 5)
	if err != nil {
		fmt.Println("stress:", err)
		return
	}
	if !slices.Equal(historical.Included, stress.Included) {
		fmt.Println("review: comparator cohort changed")
		return
	}
	fmt.Printf("prior=%d/%d frozen=%.3f holdout=%d/%d\n", priorBreaches, priorWindows, frozen, historical.Events, historical.Paired)
	fmt.Printf("brier candidate=%.4f historical=%.4f zero=%.4f\n", historical.Model.Brier, historical.Baseline.Brier, stress.Baseline.Brier)
	fmt.Printf("gain historical=%+.4f zero=%+.4f ece=%.4f\n", historical.Gain, stress.Gain, historical.Model.ECE)
	if historical.Defined && historical.Gain > 0 && stress.Gain > 0 {
		fmt.Println("review=retain candidate for independent calendar-block assessment")
	}
	// Output:
	// prior=15/120 frozen=0.125 holdout=4/24
	// brier candidate=0.0266 historical=0.1406 zero=0.1667
	// gain historical=+0.1140 zero=+0.1400 ece=0.1338
	// review=retain candidate for independent calendar-block assessment
}
