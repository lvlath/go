//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Command uncertainty_monitor compares point, fixed-width and split-conformal
// forecasts on the same chronological, engineered decision schedule.
// Run from the module root: go run examples/uncertainty_monitor.go
// Target units are net USDT per hypothetical 100 USDT nominal opportunity,
// after the same illustrative cost convention. No fills or profitability claims
// are inferred: actual executed quantities, execution costs and obligations
// require a separate reconciled ledger. All fixtures are synthetic.
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/ml/conformal"
	"github.com/lvlath/go/ml/ridge"
	"github.com/lvlath/go/numeric/matrix"
)

const (
	trainEnd         = 13 // Exclusive issuance, inclusive label/horizon cutoff.
	calibrationStart = 15 // Explicit two-step embargo after training.
	calibrationEnd   = 31
	testStart        = 33 // Explicit two-step embargo after calibration.
	testEnd          = 43
	horizon          = 2          // Fixed before labels; early outcomes never shorten it.
	lambda           = 91.0 / 6.0 // Explicit penalty chosen independently of held-out outcomes.
	fixedRadius      = 0.5        // Predeclared comparator, in nominal net USDT.
	selectionFloor   = 0.0        // Illustrative lower-bound selection threshold.
	oracleTolerance  = 1e-9       // Well-conditioned scalar ridge witness, not a kernel tolerance.
)

// outcome stores separate label readiness, first availability and target value.
// A missing label is not a numeric zero and must not enter supervised arithmetic.
type outcome struct {
	ready bool
	at    int64
	value float64
}

// fixture owns the complete scheduled issue grid and independent feature/label arrays.
// Only the adapter knows nominal target identity and availability; conformal sees paired values.
type fixture struct {
	window walkforward.Window
	obs    []walkforward.Observation
	x      []float64
	labels []outcome
}

// referencePrediction is the analytic solution of this one-feature ridge training fixture.
// Training x is symmetric over +/-1..6, y=0.5+0.5*x and mean(x^2)=91/6.
// The unpenalized intercept is 0.5; lambda=mean(x^2) halves the physical slope to 0.25.
// This witness never supplies the actual forecast path: all issued predictions use ridge.Predict.
func referencePrediction(x float64) float64 { return 0.5 + 0.25*x }

// makeFixture creates the complete engineered grid, including gaps, missing features,
// delayed labels and the fixed risk horizon. All arrays preserve original schedule indices.
// Time and storage O(n) for n scheduled opportunities.
func makeFixture() fixture {
	f := fixture{
		window: walkforward.Window{Start: 0, TrainEnd: trainEnd, CalibrationStart: calibrationStart, CalibrationEnd: calibrationEnd, TestStart: testStart, TestEnd: testEnd, MaxRows: testEnd},
		obs:    make([]walkforward.Observation, testEnd), x: make([]float64, testEnd), labels: make([]outcome, testEnd),
	}
	for i := range f.obs {
		issue := int64(i)
		f.obs[i] = walkforward.Observation{Issue: issue, HorizonEnd: issue + horizon, FeaturesReady: true, FeaturesAt: issue}
	}
	// The twelve admitted training rows are symmetric and independent of later labels.
	trainX := [...]float64{-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6}
	for i, x := range trainX {
		f.x[i] = x
		f.labels[i] = outcome{true, int64(i + horizon), 0.5 + 0.5*x}
	}
	// This final training issue overlaps its cutoff and cannot contribute to fitting.
	f.labels[trainEnd-1] = outcome{true, trainEnd + 1, 99}

	// Twelve admitted calibration errors have distinct dyadic magnitudes; rank 10 is 0.75.
	calibrationErrors := [...]float64{0.0625, -0.125, 0.1875, -0.25, 0.3125, -0.375, 0.5, -0.625, 0.6875, -0.75, 1, -1.25}
	admitted := [...]int{15, 16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 29}
	for i, index := range admitted {
		f.x[index] = float64(i%8 - 3)
		f.labels[index] = outcome{true, int64(index + horizon), referencePrediction(f.x[index]) + calibrationErrors[i]}
	}
	// Missing label at 18; label at 24 arrives after the calibration cutoff.
	f.labels[24] = outcome{true, calibrationEnd + 1, 99}
	f.obs[28].FeaturesReady, f.obs[28].FeaturesAt = false, 0
	f.labels[28] = outcome{true, 30, 99}
	f.labels[30] = outcome{true, 32, 99} // Risk overlap cannot be admitted.

	// Targets differ from selection forecasts and are deliberately not all profitable.
	// Margins avoid ambiguous selection/coverage at floating-point thresholds.
	testX := [...]float64{-4, -3, 0.5, 2, 4, 0, 5, 6, 3, 3}
	testY := [...]float64{-0.25, -0.625, 0.75, 0.375, -0.125, 0, 3, 0, 1.875, 2}
	for i, x := range testX {
		index := testStart + i
		f.x[index] = x
		f.labels[index] = outcome{true, int64(index + horizon), testY[i]}
	}
	f.obs[38].FeaturesReady, f.obs[38].FeaturesAt = false, 0
	f.labels[39].at = testEnd + 1 // Late label on an otherwise issuable row.
	f.labels[40] = outcome{}      // Still unresolved; value zero is not an outcome.
	return f
}

// snapshotAt attaches only labels already available at the requested cutoff.
// It never attaches future outcome values to an earlier fit or calibration snapshot.
// A later full reconciliation can distinguish late from missing labels.
func (f fixture) snapshotAt(cut int64) []walkforward.Observation {
	rows := slices.Clone(f.obs)
	for i := range rows {
		if rows[i].Issue >= cut {
			continue
		}
		label := f.labels[i]
		if label.ready && label.at <= cut {
			rows[i].LabelReady, rows[i].LabelAt = true, label.at
		}
	}
	return rows
}

// reconcile attaches final label metadata for retrospective scoring only.
// Neither the fitted model nor any issued forecast is constructed from this view.
func (f fixture) reconcile() []walkforward.Observation {
	rows := slices.Clone(f.obs)
	for i, label := range f.labels {
		if label.ready {
			rows[i].LabelReady, rows[i].LabelAt = true, label.at
		}
	}
	return rows
}

// design gathers one physical feature column in the supplied original-index order.
// The returned matrix owns its storage; all construction errors are propagated.
func (f fixture) design(indices []int) (*matrix.Dense, error) {
	d, err := matrix.NewZeros(len(indices), 1)
	if err != nil {
		return nil, err
	}
	for row, index := range indices {
		if err := d.Set(row, 0, f.x[index]); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// roleIndices extracts original indices from an admitted role, using either issue-time
// eligibility or retrospective target eligibility as explicitly requested.
func roleIndices(view walkforward.Result, role walkforward.Role, score bool) []int {
	indices := make([]int, 0, len(view.Rows))
	for i, a := range view.Rows {
		if a.Role == role && ((score && a.CanScore) || (!score && a.CanIssue)) {
			indices = append(indices, i)
		}
	}
	return indices
}

// issued stores frozen forecast artifacts, original indices and the unavailable model result.
// Its slices are owned by this scenario and are never changed during retrospective scoring.
type issued struct {
	trainCount, calibrationIssued int
	beta, intercept               float64
	fit, rare                     *conformal.FitResult
	indices                       []int
	points                        []conformal.Bounds
	intervals, unavailable        *conformal.IntervalResult
}

// issuePipeline fits only mature training targets, forecasts the calibration role from
// frozen ridge weights, fits the conformal radius on mature calibration labels, then
// issues the test forecasts using only Role/CanIssue. It does not score test outcomes.
// Time is dominated by the one-column ridge fit, O(n log n) calibration sort and linear admission.
func issuePipeline(ctx context.Context, f fixture) (issued, error) {
	var out issued
	train, err := walkforward.Split(ctx, f.snapshotAt(trainEnd), f.window)
	if err != nil {
		return out, err
	}
	trainIDs := roleIndices(train, walkforward.Train, true)
	out.trainCount = len(trainIDs)
	if out.trainCount != 12 {
		return out, fmt.Errorf("unexpected train count %d", out.trainCount)
	}
	trainX, err := f.design(trainIDs)
	if err != nil {
		return out, err
	}
	y := make([]float64, len(trainIDs))
	for i, index := range trainIDs {
		y[i] = f.labels[index].value
	}
	regression, err := ridge.FitWithLambda(ctx, trainX, y, lambda)
	if err != nil {
		return out, err
	}
	if regression.IsNil() || regression.Model == nil {
		return out, fmt.Errorf("ridge unavailable")
	}
	coefficients, intercept := regression.Model.Coefficients()
	if len(coefficients) != 1 || !(math.Abs(coefficients[0]-0.25) <= oracleTolerance) || !(math.Abs(intercept-0.5) <= oracleTolerance) {
		return out, fmt.Errorf("ridge differs from independent scalar solution")
	}
	out.beta, out.intercept = coefficients[0], intercept

	// Freeze the calibration predictions before consuming any calibration targets.
	issueView, err := walkforward.Split(ctx, f.obs, f.window)
	if err != nil {
		return out, err
	}
	calIDs := roleIndices(issueView, walkforward.Calibration, false)
	out.calibrationIssued = len(calIDs)
	calX, err := f.design(calIDs)
	if err != nil {
		return out, err
	}
	calPred, err := regression.Model.Predict(ctx, calX)
	if err != nil {
		return out, err
	}
	calAudit, err := walkforward.Split(ctx, f.snapshotAt(calibrationEnd), f.window)
	if err != nil {
		return out, err
	}
	rows := make([]conformal.Example, 0, len(calIDs))
	for i, index := range calIDs {
		if !(math.Abs(calPred[i]-referencePrediction(f.x[index])) <= oracleTolerance) {
			return out, fmt.Errorf("calibration prediction mismatch at %d", index)
		}
		if calAudit.Rows[index].CanScore {
			p := calPred[i]
			rows = append(rows, conformal.Example{Base: conformal.Bounds{Lower: p, Upper: p}, Target: f.labels[index].value})
		}
	}
	policy := conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 4}, MaxRows: testEnd}
	out.fit, err = conformal.Fit(ctx, rows, policy)
	if err != nil {
		return out, err
	}
	if !out.fit.Finite || out.fit.Count != 12 || out.fit.Rank != 10 || !(math.Abs(out.fit.Radius-0.75) <= oracleTolerance) {
		return out, fmt.Errorf("independent calibration witness failed")
	}
	policy.Alpha = conformal.Fraction{Num: 1, Den: 100}
	out.rare, err = conformal.Fit(ctx, rows, policy)
	if err != nil {
		return out, err
	}
	if out.rare.Finite || out.rare.Rank != 13 || out.rare.Radius != 0 || math.Signbit(out.rare.Radius) {
		return out, fmt.Errorf("rare rank should abstain")
	}

	// Test issuance uses only the issue view and immutable fitted artifacts.
	out.indices = roleIndices(issueView, walkforward.Test, false)
	testX, err := f.design(out.indices)
	if err != nil {
		return out, err
	}
	pred, err := regression.Model.Predict(ctx, testX)
	if err != nil {
		return out, err
	}
	out.points = make([]conformal.Bounds, len(pred))
	for i, p := range pred {
		if !(math.Abs(p-referencePrediction(f.x[out.indices[i]])) <= oracleTolerance) {
			return out, fmt.Errorf("test forecast mismatch at %d", out.indices[i])
		}
		out.points[i] = conformal.Bounds{Lower: p, Upper: p}
	}
	out.intervals, err = conformal.Apply(ctx, out.fit.Model, out.points)
	if err != nil {
		return out, err
	}
	out.unavailable, err = conformal.Apply(ctx, out.rare.Model, out.points)
	if err != nil {
		return out, err
	}
	if !out.intervals.Finite || out.intervals.Count != len(out.indices) || out.unavailable.Finite || out.unavailable.Intervals != nil || out.unavailable.Count != len(out.indices) {
		return out, fmt.Errorf("application availability mismatch")
	}
	for i, p := range out.points {
		b, ok := out.intervals.At(i)
		if !ok || b.Lower > p.Lower || b.Upper < p.Upper || !(math.Abs((b.Upper-b.Lower)-1.5) <= oracleTolerance) {
			return out, fmt.Errorf("interval witness failed at %d", out.indices[i])
		}
	}
	return out, nil
}

// auditMetrics separates the common known-label denominator from the selected subset.
// Width statistics are over issued finite forecasts, including unscored/refused rows.
// KnownNominal is a sum of observed hypothetical nominal targets, not executed PnL.
type auditMetrics struct {
	known, covered, selected, selectedKnown, selectedCovered, unknownSelected int
	meanWidth, p90Width, knownNominal                                         float64
}

// measure checks closed coverage and one prespecified selection rule on a common cohort.
// The nearest-rank p90 uses a private sorted copy; absent labels never enter numerical sums.
// Time O(m log m), Space O(m) for m issued rows.
func measure(f fixture, audit walkforward.Result, indices []int, intervals []conformal.Bounds) auditMetrics {
	var out auditMetrics
	widths := make([]float64, len(indices))
	for i, index := range indices {
		b := intervals[i]
		widths[i] = b.Upper - b.Lower
		out.meanWidth += widths[i]
		selected := b.Lower > selectionFloor
		if selected {
			out.selected++
		}
		if !audit.Rows[index].CanScore {
			if selected {
				out.unknownSelected++
			}
			continue
		}
		out.known++
		y := f.labels[index].value
		covered := b.Lower <= y && y <= b.Upper
		if covered {
			out.covered++
		}
		if selected {
			out.selectedKnown++
			out.knownNominal += y
			if covered {
				out.selectedCovered++
			}
		}
	}
	if len(widths) > 0 {
		out.meanWidth /= float64(len(widths))
		slices.Sort(widths)
		// ceil(9*m/10) is the one-based nearest-rank 90th percentile.
		out.p90Width = widths[(9*len(widths)+9)/10-1]
	}
	return out
}

// report prints stable operational denominators and nominal-only comparisons.
func report(name string, m auditMetrics, issuedCount int) {
	fmt.Printf("%s coverage=%d/%d selected-coverage=%d/%d selected=%d refused=%d selected-unresolved=%d mean-width=%.3f p90=%.3f known-nominal-net=%.3f\n", name, m.covered, m.known, m.selectedCovered, m.selectedKnown, m.selected, issuedCount-m.selected, m.unknownSelected, m.meanWidth, m.p90Width, m.knownNominal)
}

// run freezes predictions before retrospective admission, checks all scenario witnesses,
// and reruns the pipeline after a held-out label revision to detect future leakage.
func run() error {
	ctx := context.Background()
	f := makeFixture()
	frozen, err := issuePipeline(ctx, f)
	if err != nil {
		return err
	}
	audit, err := walkforward.Split(ctx, f.reconcile(), f.window)
	if err != nil {
		return err
	}
	// Check that future metadata did not change the issued cohort.
	if !slices.Equal(frozen.indices, roleIndices(audit, walkforward.Test, false)) {
		return fmt.Errorf("future metadata changed issue mask")
	}
	fixed := make([]conformal.Bounds, len(frozen.points))
	for i, p := range frozen.points {
		fixed[i] = conformal.Bounds{Lower: p.Lower - fixedRadius, Upper: p.Upper + fixedRadius}
	}
	pointMetrics := measure(f, audit, frozen.indices, frozen.points)
	fixedMetrics := measure(f, audit, frozen.indices, fixed)
	confMetrics := measure(f, audit, frozen.indices, frozen.intervals.Intervals)
	// Independent hand-counted witnesses on the six known targets. The three
	// unresolved issued rows must remain visible in all applicable policies.
	if frozen.calibrationIssued != 15 || len(frozen.indices) != 9 || pointMetrics != (auditMetrics{known: 6, covered: 0, selected: 7, selectedKnown: 4, selectedCovered: 0, unknownSelected: 3, knownNominal: 2.875}) {
		return fmt.Errorf("point cohort witness failed: %+v", pointMetrics)
	}
	if fixedMetrics.known != 6 || fixedMetrics.covered != 3 || fixedMetrics.selected != 7 || fixedMetrics.selectedKnown != 4 || fixedMetrics.selectedCovered != 1 || fixedMetrics.unknownSelected != 3 || fixedMetrics.knownNominal != 2.875 || !(math.Abs(fixedMetrics.meanWidth-1) <= oracleTolerance) || !(math.Abs(fixedMetrics.p90Width-1) <= oracleTolerance) {
		return fmt.Errorf("fixed cohort witness failed: %+v", fixedMetrics)
	}
	if confMetrics.known != 6 || confMetrics.covered != 5 || confMetrics.selected != 6 || confMetrics.selectedKnown != 3 || confMetrics.selectedCovered != 2 || confMetrics.unknownSelected != 3 || confMetrics.knownNominal != 2.125 || !(math.Abs(confMetrics.meanWidth-1.5) <= oracleTolerance) || !(math.Abs(confMetrics.p90Width-1.5) <= oracleTolerance) {
		return fmt.Errorf("conformal cohort witness failed: %+v", confMetrics)
	}

	// Change only one held-out outcome; refit from the same permitted prefixes.
	changed := f
	changed.labels = slices.Clone(f.labels)
	changed.labels[36].value = -3
	replayed, err := issuePipeline(ctx, changed)
	if err != nil {
		return err
	}
	unchanged := replayed.beta == frozen.beta && replayed.intercept == frozen.intercept && replayed.fit.Radius == frozen.fit.Radius && replayed.fit.Rank == frozen.fit.Rank && slices.Equal(replayed.indices, frozen.indices) && slices.Equal(replayed.points, frozen.points) && slices.Equal(replayed.intervals.Intervals, frozen.intervals.Intervals)
	if !unchanged {
		return fmt.Errorf("held-out label changed fitted or published artifacts")
	}
	revised := measure(changed, audit, replayed.indices, replayed.intervals.Intervals)
	if revised.covered != 4 || revised.known != 6 || revised.selected != confMetrics.selected {
		return fmt.Errorf("revised scoring witness failed")
	}

	fmt.Printf("schedule train=%d calibration-issued=%d calibration-scored=%d test-scheduled=%d test-issued=%d test-scored=%d\n", frozen.trainCount, frozen.calibrationIssued, frozen.fit.Count, testEnd-testStart, len(frozen.indices), confMetrics.known)
	fmt.Printf("ridge lambda=%.6f slope=%.6f intercept=%.6f\n", lambda, frozen.beta, frozen.intercept)
	fmt.Printf("conformal rank=%d/%d radius=%.6f\n", frozen.fit.Rank, frozen.fit.Count, frozen.fit.Radius)
	report("point", pointMetrics, len(frozen.indices))
	report("constant", fixedMetrics, len(frozen.indices))
	report("conformal", confMetrics, len(frozen.indices))
	fmt.Printf("rare rank=%d/%d finite=%t refused=%d coverage=undefined width=undefined\n", frozen.rare.Rank, frozen.rare.Count, frozen.unavailable.Finite, frozen.unavailable.Count)
	fmt.Printf("replay future-label-changed=true forecasts-and-radius-unchanged=%t revised-coverage=%d/%d\n", unchanged, revised.covered, revised.known)
	fmt.Println("target=net USDT per hypothetical 100 USDT nominal; executed-volume and realized-PnL unavailable")
	fmt.Println("uncertainty-monitor: PASS")
	return nil
}

// main propagates invariant failures as nonzero exits; PASS is printed only after verification.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// schedule train=12 calibration-issued=15 calibration-scored=12 test-scheduled=10 test-issued=9 test-scored=6
// ridge lambda=15.166667 slope=0.250000 intercept=0.500000
// conformal rank=10/12 radius=0.750000
// point coverage=0/6 selected-coverage=0/4 selected=7 refused=2 selected-unresolved=3 mean-width=0.000 p90=0.000 known-nominal-net=2.875
// constant coverage=3/6 selected-coverage=1/4 selected=7 refused=2 selected-unresolved=3 mean-width=1.000 p90=1.000 known-nominal-net=2.875
// conformal coverage=5/6 selected-coverage=2/3 selected=6 refused=3 selected-unresolved=3 mean-width=1.500 p90=1.500 known-nominal-net=2.125
// rare rank=13/12 finite=false refused=9 coverage=undefined width=undefined
// replay future-label-changed=true forecasts-and-radius-unchanged=true revised-coverage=4/6
// target=net USDT per hypothetical 100 USDT nominal; executed-volume and realized-PnL unavailable
// uncertainty-monitor: PASS
