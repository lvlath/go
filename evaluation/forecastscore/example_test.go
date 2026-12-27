// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test demonstrates operational binary forecast audits.
// Fixtures are engineered, reproducible records with explicit horizons and frozen predictions;
// they are not historical measurements or evidence of deployment readiness.
// AI-Hints: keep the historical reference frozen and preserve masks in every stress replay.
package forecastscore_test

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// ExampleScoreBinary_manufacturingQuality audits defect forecasts before changing inspection staffing.
// A lower global squared loss does not rule out high-risk underestimation or missing reference evidence.
//
// What:
//   - Compare the candidate and legacy defect-probability reports before an inspection review.
//
// Why:
//   - A lower global squared loss does not rule out high-risk underestimation or missing
//     reference evidence.
//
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
//     Compare the candidate's occupied highest-risk interval with the legacy model's empty
//     interval; no evidence in a legacy bin is not evidence of perfect calibration.
//
// Behavior highlights:
//   - Four equal-width bins; the two highest-bin occupancies are independent.
//
// Inputs:
//   - Sixteen engineered lots, pre-inspection candidate/legacy probabilities, known reject
//     labels and an explicit review gap.
//
// Returns:
//   - A deterministic stdout audit of coverage, Brier, Gain, ECE, bin counts and the
//     highest-risk discrepancy.
//
// Errors:
//   - Unexpected ScoreBinary errors are printed and terminate the example; the complete Output
//     contract then fails.
//
// Determinism:
//   - Fixed source order, frozen probabilities and explicit partitions; no external data or
//     wall-clock dependency.
//
// Complexity:
//   - One O(n+b) scoring call; O(n+b) detached output and O(b*W) private bits.
//
// Notes:
//   - The expected-defect count is an approximate display computed from the rounded Mean, not
//     a reconstructed ECE numerator. The review trigger is not a safety threshold.
//
// AI-Hints:
//   - calibration estimates from a few lots are descriptive, not proof of a safety limit.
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
	// The same interval boundaries apply to both sides, but membership is independent.
	high := result.Model.Bins[bins-1]
	legacyHigh := result.Baseline.Bins[bins-1]
	fmt.Printf("highest-band candidate=%d legacy=%d legacy-defined=%t\n", high.Count, legacyHigh.Count, legacyHigh.Defined)
	// This expected count is a descriptive display from a rounded mean, not an ECE numerator.
	// An observed excess of defects can justify further review, but not a fitted correction.
	fmt.Printf("highest-band expected-rejects~=%.2f observed=%d\n", float64(high.Count)*high.Mean, high.Events)
	// A predeclared caller-owned review trigger, not an automatic deployment rule.
	const reviewGap = .10
	if high.Defined && high.Observed-high.Mean > reviewGap {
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
	// highest-band candidate=4 legacy=0 legacy-defined=false
	// highest-band expected-rejects~=3.31 observed=4
	// review=high-risk band underpredicts defects; retain inspection controls
}

// ExampleScoreBinary_rareEquipmentFailure distinguishes a low rare-event Brier from useful risk ranking.
// Rare events permit deceptively small Brier even for useless constant forecasts; the operational policy needs separate evidence.
//
// What:
//   - Compare a failure predictor with two fixed comparators and review a predeclared
//     inspection budget.
//
// Why:
//   - Rare events permit deceptively small Brier even for useless constant forecasts; the
//     operational policy needs separate evidence.
//
// Scenario:
//   - Maintenance evaluates a next-shift failure predictor on 40 monitored pump shifts.
//   - The earlier maintenance period recorded 2 failures in 100 shifts; this rate is frozen.
//   - A zero forecast is a stress comparator, not an acceptable alarm policy.
//
// Implementation:
//   - Stage 1: Record the same candidate probabilities and later failure labels for both comparisons.
//   - Stage 2: Score against the frozen historical rate and separately against zero.
//   - Stage 3: Report mean confidence, prevalence, losses and calibration on the same cohort.
//     Evaluate the predeclared alarm threshold and crew capacity separately from the scoring API.
//
// Behavior highlights:
//   - Historical and zero forecasts are evaluated on identical source indices; alert
//     statistics are caller-owned.
//
// Inputs:
//   - Forty engineered pump shifts, previous-period rate 2/100, one matured failure, fixed
//     alert threshold and crew capacity.
//
// Returns:
//   - A deterministic report of prevalence, both gains, ECE, false alerts, missed events and
//     capacity excess.
//
// Errors:
//   - Unexpected ScoreBinary errors are printed and terminate the example; the complete Output
//     contract then fails.
//
// Determinism:
//   - Fixed source order, frozen probabilities and explicit partitions; no external data or
//     wall-clock dependency.
//
// Complexity:
//   - Two O(n+b) scoring calls, O(n) fixture preparation and O(n+b) output per call.
//
// Notes:
//   - The fixed example policy is not trained or tuned by the package; retain scheduled
//     controls when the audit is insufficient.
//
// AI-Hints:
//   - a constant zero forecast has no ranking ability; never use test frequency as a fitted
//     baseline.
func ExampleScoreBinary_rareEquipmentFailure() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	const historicalRate = 2.0 / 100
	const bins = 10
	const alertThreshold = .15
	// Only six shifts can receive the additional manual inspection in this audit window.
	const inspectionCapacity = 6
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
	historical, err := forecastscore.ScoreBinary(ctx, rows, bins)
	if err != nil {
		fmt.Println("historical:", err)
		return
	}
	stress, err := forecastscore.ScoreBinary(ctx, zeroRows, bins)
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
	// ECE exposes confidence bias but is not an alarm-ranking measure.
	fmt.Printf("ece candidate=%.4f historical=%.4f zero=%.4f\n", historical.Model.ECE, historical.Baseline.ECE, stress.Baseline.ECE)
	// Operational evidence is computed by the caller, using the same fully admitted shifts.
	fmt.Printf("alerts=%d caught=%d/%d; investigate ranking and calibration\n", alerts, caught, historical.Events)
	fmt.Printf("false-alerts=%d missed=%d capacity=%d over-capacity=%d\n", alerts-caught, historical.Events-caught, inspectionCapacity, max(0, alerts-inspectionCapacity))
	// The fixed threshold missed the only failure and exceeded capacity; do not retune on this test.
	if caught < historical.Events || alerts > inspectionCapacity {
		fmt.Println("review=retain scheduled inspections; investigate on a new calibration period")
	}
	// Output:
	// shifts=40 events=1 predicted=0.1255 observed=0.0250
	// brier candidate=0.03646 historical=0.02440 zero=0.02500
	// gain historical=-0.01207 zero=-0.01146
	// ece candidate=0.1005 historical=0.0050 zero=0.0250
	// alerts=10 caught=0/1; investigate ranking and calibration
	// false-alerts=10 missed=1 capacity=6 over-capacity=4
	// review=retain scheduled inspections; investigate on a new calibration period
}

// ExampleScoreBinary_paymentReviewCoverage shows why a good score on incomplete records is insufficient.
// A positive Gain on a selective cohort cannot justify release if coverage is insufficient.
//
// What:
//   - Audit two fraud-probability streams with independent outages and unresolved chargeback
//     labels.
//
// Why:
//   - A positive Gain on a selective cohort cannot justify release if coverage is
//     insufficient.
//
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
// Behavior highlights:
//   - Original authorization positions survive; zero-stress replay changes only available
//     reference values.
//
// Inputs:
//   - Sixteen engineered authorizations, five bins, independent validity flags and a
//     predeclared scheduled coverage floor.
//
// Returns:
//   - A deterministic report of marginal and joint counts, excluded IDs, both coverage
//     denominators and comparator results.
//
// Errors:
//   - Unexpected ScoreBinary errors are printed and terminate the example; the complete Output
//     contract then fails.
//
// Determinism:
//   - Fixed source order, frozen probabilities and explicit partitions; no external data or
//     wall-clock dependency.
//
// Complexity:
//   - Two O(n+b) scoring calls, O(n) stress input copy and O(n+b) detached output per call.
//
// Notes:
//   - Missingness categories overlap; do not sum them as excluded positions. The scheduled and
//     mature-target ratios have different denominators.
//
// AI-Hints:
//   - do not fill missing model output with zero, or unresolved chargebacks with false labels.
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
	// Use the same explicit partition in both audits.
	const bins = 5
	result, err := forecastscore.ScoreBinary(context.Background(), rows, bins)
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
	// Audit independent loss of evidence: these categories overlap and must not be summed.
	fmt.Printf("missing candidate=%d reference=%d mature-label=%d\n", result.Rows-result.Models, result.Rows-result.Baselines, result.Rows-result.Targets)
	// Report both denominators; the scheduled grid and mature-target population answer different questions.
	fmt.Printf("coverage scheduled=%d/%d mature=%d/%d\n", result.Paired, result.Rows, result.Paired, result.Targets)
	// A stress replay must retain the reference's original availability. Filling the
	// missing baseline on authorization 73012 would otherwise admit another fraud label.
	stressRows := append([]forecastscore.BinaryRow(nil), rows...)
	for i := range stressRows {
		if stressRows[i].BaselineValid {
			stressRows[i].Baseline = 0
		}
	}
	stress, err := forecastscore.ScoreBinary(context.Background(), stressRows, bins)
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
	const coverageNumerator, coverageDenominator = 3, 4
	if result.Paired*coverageDenominator < result.Rows*coverageNumerator {
		fmt.Println("review=hold; common coverage below 75%")
	}
	// Output:
	// scheduled=16 model=13 baseline=13 mature=13
	// model+mature=11 baseline+mature=11 paired=10 events=3
	// gain=+0.0706 model-ece=0.2030 baseline-ece=0.2300
	// excluded authorizations=[73011 73012 73013 73014 73015 73016]
	// missing candidate=3 reference=3 mature-label=3
	// coverage scheduled=10/16 mature=10/13
	// zero-stress paired=10 brier=0.3000 gain=+0.2421
	// review=hold; common coverage below 75%
}

// ExampleScoreBinary_equalECEDifferentSkill demonstrates why zero grouped ECE cannot select a model.
// Zero ECE does not imply equal forecast quality or the same concentration of uncertain forecasts.
//
// What:
//   - Expose the difference between grouped calibration and proper squared loss using a
//     balanced acceptance witness.
//
// Why:
//   - Zero ECE does not imply equal forecast quality or the same concentration of uncertain
//     forecasts.
//
// Scenario:
//   - A battery quality audit uses an engineered 16-unit acceptance fixture with balanced outcomes.
//   - A coarse model resolves some units and leaves others at 0.5; a reference predicts 0.5 for all.
//   - A separate perfect oracle is an explanatory lower bound only, not an eligible live forecast.
//
// Implementation:
//   - Stage 1: Construct four repetitions of the same exact dyadic witness.
//   - Stage 2: Evaluate coarse versus constant and retrospective oracle versus constant.
//   - Stage 3: Compare Brier and ECE alongside different bin occupancies; refine to four
//     intervals to expose the mid-confidence group that still requires manual review.
//
// Behavior highlights:
//   - Refining two intervals to four isolates the ambiguous band while preserving the
//     squared-score law.
//
// Inputs:
//   - Sixteen engineered units, explicit two- and four-bin partitions and a retrospective
//     perfect witness.
//
// Returns:
//   - A deterministic report of Brier, ECE, Gain, occupancy and mid-confidence review counts.
//
// Errors:
//   - Unexpected ScoreBinary errors are printed and terminate the example; the complete Output
//     contract then fails.
//
// Determinism:
//   - Fixed source order, frozen probabilities and explicit partitions; no external data or
//     wall-clock dependency.
//
// Complexity:
//   - Three O(n+b) scoring calls, O(n) fixture storage and O(n+b) per result.
//
// Notes:
//   - The perfect witness uses known outcomes solely as a lower bound and is not an eligible
//     forecast.
//
// AI-Hints:
//   - the oracle uses outcomes deliberately and must never enter a held-out model competition.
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
	const coarseBins = 2
	r, err := forecastscore.ScoreBinary(ctx, rows, coarseBins)
	if err != nil {
		fmt.Println("coarse:", err)
		return
	}
	lower, err := forecastscore.ScoreBinary(ctx, perfect, coarseBins)
	if err != nil {
		fmt.Println("oracle:", err)
		return
	}
	fmt.Printf("units=%d prevalence=%.3f\n", r.Paired, r.Observed)
	fmt.Printf("brier oracle=%.3f coarse=%.3f constant=%.3f\n", lower.Model.Brier, r.Model.Brier, r.Baseline.Brier)
	fmt.Printf("ece oracle=%.3f coarse=%.3f constant=%.3f\n", lower.Model.ECE, r.Model.ECE, r.Baseline.ECE)
	fmt.Printf("coarse bins=%d/%d constant bins=%d/%d gain=%.3f\n", r.Model.Bins[0].Count, r.Model.Bins[1].Count, r.Baseline.Bins[0].Count, r.Baseline.Bins[1].Count, r.Gain)
	// A finer diagnostic partition exposes the ambiguous [0.5,0.75) interval explicitly.
	const refinedBins, ambiguousBin = 4, 2
	refined, err := forecastscore.ScoreBinary(ctx, rows, refinedBins)
	if err != nil {
		fmt.Println("refined:", err)
		return
	}
	candidateMid := refined.Model.Bins[ambiguousBin]
	referenceMid := refined.Baseline.Bins[ambiguousBin]
	fmt.Printf("mid-confidence review candidate=%d/%d constant=%d/%d observed=%.3f\n", candidateMid.Count, refined.Paired, referenceMid.Count, refined.Paired, candidateMid.Observed)
	fmt.Printf("refined brier=%.3f gain=%.3f ece=%.3f\n", refined.Model.Brier, refined.Gain, refined.Model.ECE)
	// Output:
	// units=16 prevalence=0.500
	// brier oracle=0.000 coarse=0.125 constant=0.250
	// ece oracle=0.000 coarse=0.000 constant=0.000
	// coarse bins=4/12 constant bins=0/16 gain=0.125
	// mid-confidence review candidate=8/16 constant=16/16 observed=0.500
	// refined brier=0.125 gain=0.125 ece=0.000
}

// ExampleScoreBinary_frozenServiceReference compares a service-level breach predictor to a past-period rate.
// Temporal blocks can differ in calibration and gain even under an identical historical reference.
//
// What:
//   - Evaluate next-hour SLA breach probabilities against a frequency frozen before test.
//
// Why:
//   - Temporal blocks can differ in calibration and gain even under an identical historical
//     reference.
//
// Scenario:
//   - An SRE team evaluates next-hour SLA breach probabilities for 24 service-hour opportunities.
//   - The previous week recorded 15 breaches across 120 eligible windows; freeze that frequency.
//   - The held-out service-hour forecasts were recorded before their breach outcomes matured.
//
// Implementation:
//   - Stage 1: Join the fixed predictions and mature labels without learning from test outcomes.
//   - Stage 2: Compare against the frozen rate and a separate zero stress forecast on identical rows.
//   - Stage 3: Inspect independent ECE and Brier gain; also evaluate the two chronological
//     service blocks separately with the identical frozen reference, without averaging reports.
//
// Behavior highlights:
//   - The original holdout and two disjoint chronological blocks are scored from rows, never
//     reconstructed from rounded reports.
//
// Inputs:
//   - Twenty-four engineered service-hour observations, historical rate 15/120, five bins and
//     two fixed 12-hour blocks.
//
// Returns:
//   - A deterministic pooled and blockwise audit of both Brier comparators and independent
//     calibration evidence.
//
// Errors:
//   - Unexpected ScoreBinary errors are printed and terminate the example; the complete Output
//     contract then fails.
//
// Determinism:
//   - Fixed source order, frozen probabilities and explicit partitions; no external data or
//     wall-clock dependency.
//
// Complexity:
//   - Two O(n+b) full-cohort calls plus two disjoint block calls, O(n+b) output per full
//     report.
//
// Notes:
//   - The block scores are descriptive evidence, not an independence or statistical
//     significance claim. The zero reference is a stress comparator.
//
// AI-Hints:
//   - service-hour outcomes can be dependent; positive gain is not statistical significance.
func ExampleScoreBinary_frozenServiceReference() {
	// Adapt a fully available record to the explicit independent mask contract.
	row := func(model, baseline float64, event bool) forecastscore.BinaryRow {
		return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
			ModelValid: true, BaselineValid: true, EventValid: true}
	}
	// The historical reference is fitted before this fixture's evaluation period.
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
	const bins = 5
	historical, err := forecastscore.ScoreBinary(ctx, rows, bins)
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
	stress, err := forecastscore.ScoreBinary(ctx, zeroRows, bins)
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
	// Inspect two disjoint 12-hour service blocks without changing the historical comparator.
	// This is a descriptive stability audit, not a confidence interval for the gain.
	const blockHours = 12
	// The fixed 24-row fixture has exactly two full blocks; no compacted rows are used.
	for start := 0; start < len(rows); start += blockHours {
		end := start + blockHours
		block, err := forecastscore.ScoreBinary(ctx, rows[start:end], bins)
		if err != nil {
			fmt.Println("block:", err)
			return
		}
		fmt.Printf("hours=%02d-%02d paired=%d events=%d gain=%+.4f ece=%.4f\n", start, end-1, block.Paired, block.Events, block.Gain, block.Model.ECE)
	}
	// Pooled metrics were calculated from the original rows above, not by averaging these blocks.
	if historical.Defined && historical.Gain > 0 && stress.Gain > 0 {
		fmt.Println("review=retain candidate for independent calendar-block assessment")
	}
	// Output:
	// prior=15/120 frozen=0.125 holdout=4/24
	// brier candidate=0.0266 historical=0.1406 zero=0.1667
	// gain historical=+0.1140 zero=+0.1400 ece=0.1338
	// hours=00-11 paired=12 events=2 gain=+0.1165 ece=0.1242
	// hours=12-23 paired=12 events=2 gain=+0.1115 ece=0.1433
	// review=retain candidate for independent calendar-block assessment
}
