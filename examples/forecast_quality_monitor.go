//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Monitor an immutable ARIMA release versus persistence on matured targets.
// Run: go run ./examples/forecast_quality_monitor.go
// Engineered demand levels and three preserved historical *fixtures*, not an
// exchange feed, investment recommendation or statistical release guarantee.
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"
	"time"

	"github.com/lvlath/go/econometrics/arima"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/stochastic/bootstrap"
	"github.com/lvlath/go/timeseries/cusum"
	"github.com/lvlath/go/timeseries/series"
)

// exactRows is a deliberately slow independent rational oracle, only for this
// small admitted fixture. It never reconstructs Gain from rounded MAEs.
func exactRows(rows []pairedloss.Row, trace pairedloss.Result) error {
	if len(trace.Paired) != len(rows) || len(trace.RowDelta) != len(rows) {
		return fmt.Errorf("trace length mismatch")
	}
	var model, base big.Rat
	var a, m, b, p uint64
	for i, r := range rows {
		if r.ActualValid {
			a++
		}
		if r.ModelValid {
			m++
		}
		if r.BaselineValid {
			b++
		}
		paired := r.ActualValid && r.ModelValid && r.BaselineValid
		if trace.Paired[i] != paired {
			return fmt.Errorf("pair mask at %d", i)
		}
		var delta float64
		if paired {
			p++
			x := new(big.Rat).SetFloat64(r.Actual)
			em := new(big.Rat).Sub(x, new(big.Rat).SetFloat64(r.Model))
			em.Abs(em)
			eb := new(big.Rat).Sub(x, new(big.Rat).SetFloat64(r.Baseline))
			eb.Abs(eb)
			model.Add(&model, em)
			base.Add(&base, eb)
			delta, _ = new(big.Rat).Sub(eb, em).Float64()
		}
		if math.Float64bits(delta) != math.Float64bits(trace.RowDelta[i]) {
			return fmt.Errorf("row delta at %d", i)
		}
	}
	want := pairedloss.Summary{Scheduled: uint64(len(rows)), ActualCount: a, ModelCount: m, BaselineCount: b, PairedCount: p, CoverageDefined: a > 0, LossDefined: p > 0}
	if a > 0 {
		want.Coverage = exactMean(int64(p), int64(a))
	} // Small, bounded fixture.
	if p > 0 {
		denom := big.NewRat(int64(p), 1)
		want.ModelMAE, _ = new(big.Rat).Quo(&model, denom).Float64()
		want.BaseMAE, _ = new(big.Rat).Quo(&base, denom).Float64()
		want.Gain, _ = new(big.Rat).Quo(new(big.Rat).Sub(&base, &model), denom).Float64()
	}
	return checkSummary(trace.Summary, want)
}

// monitorRelease fits once; forecasts for each target are computed only from
// the available prefix. The missing candidate at monitored slot four is an
// availability failure, not a zero forecast or a missing observed demand.
func monitorRelease(ctx context.Context) error {
	const trainN, calN = 13, 6
	increments := []float64{2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 3, 4, 2, 3, -2, -3, -2, -1, 3, 4, 2, 3}
	levels := []float64{200}
	for _, v := range increments {
		levels = append(levels, levels[len(levels)-1]+v)
	}
	start := time.Date(2026, 1, 5, 0, 0, 0, 0, time.UTC)
	times := make([]int64, len(levels))
	for i := range times {
		times[i] = start.Add(time.Duration(i) * 24 * time.Hour).UnixNano()
	}
	grid, err := series.Validate(times, levels, series.GridOptions{CadenceNS: int64(24 * time.Hour)})
	if err != nil {
		return err
	}
	if grid.Samples != len(levels) || len(grid.Gaps) != 0 {
		return fmt.Errorf("demand grid admission")
	}
	fit, err := arima.FitIntegrated(ctx, levels[:trainN], 1, true)
	if err != nil {
		return err
	}
	frozenID := fit.Model.ID()
	drift := fit.Model.Parameters().Drift
	if math.Abs(drift-3) > 1e-8 {
		return fmt.Errorf("training drift: %g", drift)
	}
	// All target labels mature one day after origin; arrival is modeled at close.
	// Store issue and target coordinates independently of the scoring row.
	rows := make([]pairedloss.Row, len(levels)-trainN)
	for i := range rows {
		target := trainN + i
		r := pairedloss.Row{Baseline: levels[target-1], BaselineValid: true}
		if i != calN+4 {
			pred, e := fit.Model.ForecastNext(ctx, levels[:target])
			if e != nil {
				return e
			}
			if pred.Horizon != 1 || len(pred.Mean) != 1 || len(pred.Variance) != 1 || pred.Variance[0] <= 0 {
				return fmt.Errorf("invalid forecast artifact")
			}
			r.Model, r.ModelValid = pred.Mean[0], true
			if math.Abs(r.Model-r.Baseline-3) > 1e-8 {
				return fmt.Errorf("unexpected one-step forecast at %d", target)
			}
		}
		// Only after issuing the prediction do we attach the matured target.
		r.Actual, r.ActualValid = levels[target], true
		rows[i] = r
	}
	if fit.Model.ID() != frozenID {
		return fmt.Errorf("model identity changed")
	}
	cal, err := pairedloss.ScoreRows(ctx, rows[:calN])
	if err != nil {
		return err
	}
	if err = exactRows(rows[:calN], cal); err != nil {
		return err
	}
	if cal.PairedCount != calN {
		return fmt.Errorf("incomplete calibration")
	}
	baseline, err := stats.SummarizePopulation(cal.RowDelta)
	if err != nil {
		return err
	}
	if math.Abs(baseline.Mean-2) > 1e-8 || math.Abs(baseline.Variance-1) > 1e-8 {
		return fmt.Errorf("calibration mismatch")
	}
	opts := cusum.Options{Center: baseline.Mean, Scale: math.Sqrt(baseline.Variance), Allowance: .5, Threshold: 7}
	monitor := rows[calN:]
	trace, err := pairedloss.ScoreRows(ctx, monitor)
	if err != nil {
		return err
	}
	if err = exactRows(monitor, trace); err != nil {
		return err
	}
	if trace.PairedCount != 11 || trace.ActualCount != 12 || math.Abs(trace.Gain-1) > 1e-8 {
		return fmt.Errorf("monitor cohort mismatch: %+v", trace.Summary)
	}
	alarms, err := cusum.Analyze(ctx, trace.RowDelta, trace.Paired, opts)
	if err != nil {
		return err
	}
	if len(alarms.Events) != 1 || alarms.Events[0].Index != 6 || alarms.Events[0].Side != cusum.Down || math.Abs(alarms.Events[0].Score-9) > 1e-7 {
		return fmt.Errorf("unexpected degradation ledger: %+v", alarms.Events)
	}
	// Independent exact fold combination; persisted binary state is not a source
	// identity. These two explicit, disjoint ranges share model, units and horizon.
	var merged, serial pairedloss.Accumulator
	if err = serial.AddRows(ctx, monitor); err != nil {
		return err
	}
	folds := []span{{0, 6}, {6, len(monitor)}}
	for _, f := range folds {
		var a, b pairedloss.Accumulator
		if err = a.AddRows(ctx, monitor[f.start:f.end]); err != nil {
			return err
		}
		raw, e := a.MarshalBinary()
		if e != nil {
			return e
		}
		if len(raw) != 586 {
			return fmt.Errorf("PLL1 length %d", len(raw))
		}
		if err = b.UnmarshalBinary(raw); err != nil {
			return err
		}
		if err = merged.Merge(&b); err != nil {
			return err
		}
	}
	ma, err := merged.MarshalBinary()
	if err != nil {
		return err
	}
	sa, err := serial.MarshalBinary()
	if err != nil {
		return err
	}
	sum, err := merged.Summary()
	if err != nil {
		return err
	}
	if !bytes.Equal(ma, sa) || sum != trace.Summary {
		return fmt.Errorf("disjoint-fold replay mismatch")
	}
	// Failed late chunk must not publish any alarm or mutate its numeric state.
	live, err := cusum.New(opts)
	if err != nil {
		return err
	}
	first, err := live.PushBatch(ctx, trace.RowDelta[:6], trace.Paired[:6])
	if err != nil {
		return err
	}
	before := live.Snapshot()
	if failed, e := live.PushBatch(ctx, []float64{-3, math.NaN()}, nil); !errors.Is(e, cusum.ErrValue) || failed != nil || live.Snapshot() != before {
		return fmt.Errorf("CUSUM chunk rollback: %v", e)
	}
	restarted, err := cusum.New(opts)
	if err != nil {
		return err
	}
	if err = restarted.Restore(before); err != nil {
		return err
	}
	second, err := restarted.PushBatch(ctx, trace.RowDelta[6:], trace.Paired[6:])
	if err != nil {
		return err
	}
	if !slices.Equal(append(first.Clone().Events, second.Events...), alarms.Events) || second.Final != alarms.Final {
		return fmt.Errorf("CUSUM restart mismatch")
	}
	fmt.Printf("demand slots=%d train=%d calibration=%d monitor=%d drift=%.3f\n", grid.Samples, trainN, calN, len(monitor), drift)
	fmt.Printf("frozen gain baseline center=%.3f scale=%.3f allowance=%.1f threshold=%.1f\n", opts.Center, opts.Scale, opts.Allowance, opts.Threshold)
	for i, r := range monitor {
		target := trainN + calN + i
		modelText, deltaText := "NA", "NA"
		if r.ModelValid {
			modelText = fmt.Sprintf("%.1f", r.Model)
		}
		if trace.Paired[i] {
			deltaText = fmt.Sprintf("%+.1f", trace.RowDelta[i])
		}
		fmt.Printf("slot=%02d origin=%s target=%s actual=%.1f candidate=%s persistence=%.1f gain=%s\n", i, start.Add(time.Duration(target-1)*24*time.Hour).Format("01-02"), start.Add(time.Duration(target)*24*time.Hour).Format("01-02"), r.Actual, modelText, r.Baseline, deltaText)
	}
	for _, e := range alarms.Events {
		fmt.Printf("degradation slot=%d target=%s side=%+d score=%.3f\n", e.Index, start.Add(time.Duration(int64(trainN+calN)+e.Index)*24*time.Hour).Format("01-02"), e.Side, e.Score)
	}
	fmt.Printf("paired=%d/%d coverage=%.2f%% modelMAE=%.3f baselineMAE=%.3f gain=%+.3f gate=%t\n", sum.PairedCount, sum.ActualCount, sum.Coverage*100, sum.ModelMAE, sum.BaseMAE, sum.Gain, sum.Coverage >= .95 && sum.Gain > 0)
	fmt.Printf("checkpoint bytes=%d restart next=%d exact folds=%d\n", len(ma), second.Final.Next, len(folds))
	// One moving block per replicate estimates the distribution of two-target
	// local Gain, NOT a full-horizon confidence interval. Keep fold and gap
	// boundaries; skip runs shorter than the declared block (report the skip).
	const block, reps = 2, 256
	for _, f := range folds {
		for lo := f.start; lo < f.end; {
			if !trace.Paired[lo] {
				lo++
				continue
			}
			hi := lo + 1
			for hi < f.end && trace.Paired[hi] {
				hi++
			}
			if hi-lo < block {
				fmt.Printf("bootstrap skip [%d,%d): shorter than %d\n", lo, hi, block)
				lo = hi
				continue
			}
			draws, e := bootstrap.SampleMovingIndices(ctx, hi-lo, block, block, reps, uint64(17+lo))
			if e != nil {
				return e
			}
			if draws.Completed != reps || len(draws.Indices) != reps {
				return fmt.Errorf("incomplete bootstrap")
			}
			minGain, maxGain := math.Inf(1), math.Inf(-1)
			for _, ids := range draws.Indices {
				if len(ids) != block || ids[0] < 0 || ids[1] != ids[0]+1 || ids[1] >= hi-lo {
					return fmt.Errorf("inadmissible moving block")
				}
				sample := []pairedloss.Row{monitor[lo+ids[0]], monitor[lo+ids[1]]}
				s, e := pairedloss.SummarizeRows(ctx, sample)
				if e != nil {
					return e
				}
				if s.PairedCount != block {
					return fmt.Errorf("block crossed an unavailable target")
				}
				minGain, maxGain = min(minGain, s.Gain), max(maxGain, s.Gain)
			}
			// Exhaust the tiny support independently. A pinned 256-draw fixture is
			// expected to exercise both extrema; a miss is a fixture failure, not
			// evidence that a bootstrap must always sample its full support.
			minRef, maxRef := math.Inf(1), math.Inf(-1)
			for j := lo; j+block <= hi; j++ {
				v := (trace.RowDelta[j] + trace.RowDelta[j+1]) / 2
				minRef, maxRef = min(minRef, v), max(maxRef, v)
			}
			if math.Abs(minGain-minRef) > 1e-8 || math.Abs(maxGain-maxRef) > 1e-8 {
				return fmt.Errorf("seeded block support mismatch")
			}
			fmt.Printf("bootstrap run=[%d,%d) draws=%d block=%d localGain=[%+.3f,%+.3f]\n", lo, hi, draws.Completed, block, minGain, maxGain)
			lo = hi
		}
	}
	return nil
}

const gapSlot = 9

// Preserved scalar and chunk regression.
func auditOriginalCUSUM() error {
	ctx := context.Background()
	// Preserve the original fixture, including the declared missing slot.
	x := []float64{0, 2, -3, 1, 0, -2, 20, 25, 30, math.NaN(), -20, -25, -30, 0, 1}
	mask := make([]bool, len(x))
	for i := range mask {
		mask[i] = i != gapSlot // Explicitly admit every slot except the missing return.
	}
	o := cusum.Options{Scale: 10, Allowance: 0.5, Threshold: 4} // Basis-point calibration is frozen.
	// The quiet prefix does not accumulate evidence; the three large returns
	// contribute 1.5, 2 and 2.5 normalized units on either side of the gap.
	want := []cusum.Event{{Index: 8, Side: cusum.Up, Score: 6}, {Index: 12, Side: cusum.Down, Score: 6}}
	batch, err := cusum.Detect(ctx, x, mask, o)
	if err != nil {
		return err
	}
	whole, err := cusum.Analyze(ctx, x, mask, o)
	if err != nil {
		return err
	}
	if !slices.Equal(batch, want) || !slices.Equal(whole.Events, want) {
		return fmt.Errorf("unexpected golden event ledger: %v / %v", batch, whole.Events)
	}
	// The final two quiet observations leave both accumulators at positive zero.
	if whole.Final.Next != int64(len(x)) || math.Float64bits(whole.Final.Positive) != 0 || math.Float64bits(whole.Final.Negative) != 0 {
		return fmt.Errorf("unexpected final state: %+v", whole.Final)
	}

	s, err := cusum.New(o)
	if err != nil {
		return err
	}
	count := 0
	for i, v := range x {
		if i == gapSlot {
			// Exercise Restore with an independently specified expected configuration.
			next, newErr := cusum.New(o)
			if newErr != nil {
				return newErr
			}
			if restoreErr := next.Restore(s.Snapshot()); restoreErr != nil {
				return restoreErr
			}
			s = next // The old receiver is no longer used.
		}
		e, ok, pushErr := s.Push(v, mask[i])
		if pushErr != nil {
			return pushErr
		}
		if ok {
			if count >= len(want) || e != want[count] {
				return fmt.Errorf("scalar/golden mismatch at %d", i)
			}
			count++
		}
	}
	if count != len(want) || s.Snapshot() != whole.Final {
		return fmt.Errorf("scalar replay mismatch: count=%d state=%+v", count, s.Snapshot())
	}

	// A separate split before the first alarm exercises nonzero carried evidence.
	const split = 8
	first, err := cusum.Analyze(ctx, x[:split], mask[:split], o)
	if err != nil {
		return err
	}
	if len(first.Events) != 0 || first.Final.Next != split || first.Final.Positive != 3.5 {
		return fmt.Errorf("unexpected pre-alarm checkpoint: %+v", first)
	}
	resumed, err := cusum.NewFromState(first.Final)
	if err != nil {
		return err
	}
	second, err := resumed.PushBatch(ctx, x[split:], mask[split:])
	if err != nil {
		return err
	}
	joined := append(first.Clone().Events, second.Events...)
	if !slices.Equal(joined, want) || second.Final != whole.Final || resumed.Snapshot() != whole.Final {
		return fmt.Errorf("chunk replay mismatch: %v", joined)
	}
	for _, e := range joined {
		fmt.Printf("bar=%d side=%+d score=%.2f\n", e.Index, e.Side, e.Score)
	}
	fmt.Println("PASS: cusum causal restart and gap isolation")
	return nil
}

// Preserved decimal-return fold regression.
func auditOriginalDecimalFolds() error {
	// Engineered decimal returns; no historical performance claim. Each fold is a
	// disjoint chronological range of a single already aligned target version.
	actual := []float64{.02, -.01, .04, -.02, .01, -.03, .02, 0, .01, -.04, .02, .03}
	forecast := []float64{.01, -.005, .02, -.01, .005, -.015, .01, 0, .005, -.02, .01, .015}
	rows := make([]pairedloss.Row, len(actual))
	for i := range rows {
		rows[i] = pairedloss.Row{Actual: actual[i], Model: forecast[i], Baseline: 0, ActualValid: i != 4, ModelValid: i != 6, BaselineValid: true}
	}
	result, err := pairedloss.ScoreRows(context.Background(), rows)
	if err != nil {
		return err
	}
	var total, serial pairedloss.Accumulator
	const foldSize = 4
	for start := 0; start < len(rows); start += foldSize {
		end := min(start+foldSize, len(rows))
		var fold pairedloss.Accumulator
		for _, row := range rows[start:end] {
			if err = fold.Add(row); err != nil {
				return err
			}
			if err = serial.Add(row); err != nil {
				return err
			}
		}
		frame, e := fold.MarshalBinary()
		if e != nil {
			return e
		}
		var restored pairedloss.Accumulator
		if e = restored.UnmarshalBinary(frame); e != nil {
			return e
		}
		if e = total.Merge(&restored); e != nil {
			return e
		}
		fmt.Printf("fold [%d,%d) checkpoint=%d bytes\n", start, end, len(frame))
	}
	merged, err := total.Summary()
	if err != nil {
		return err
	}
	a, err := total.MarshalBinary()
	if err != nil {
		return err
	}
	b, err := serial.MarshalBinary()
	if err != nil {
		return err
	}
	if !bytes.Equal(a, b) || merged != result.Summary || merged.PairedCount != 10 || merged.ActualCount != 11 || !merged.LossDefined || merged.Gain <= 0 {
		return fmt.Errorf("evaluation invariant failed")
	}
	fmt.Printf("scheduled=%d paired=%d actual=%d coverage=%.2f%%\n", merged.Scheduled, merged.PairedCount, merged.ActualCount, 100*merged.Coverage)
	fmt.Printf("model MAE=%.4f baseline MAE=%.4f gain=%.4f\n", merged.ModelMAE, merged.BaseMAE, merged.Gain)
	fmt.Println("PASS pairedloss forecast evaluation")
	return nil
}

// observation contains prealigned integer-basis-point forecasts with independent
// availability. In a live pipeline the observation key also includes profile,
// decision ID, horizon and target version; the label must already be mature.
type observation struct {
	actual, model           int64
	actualValid, modelValid bool
}

type span struct{ start, end int }

// abs returns the magnitude of a small engineered integer difference. All
// fixture operands are below 1000 bps; MinInt64 is outside this local oracle.
func abs(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

// exactMean converts the independently accumulated fixture integer ratio once.
// The denominator is positive whenever this helper is called.
func exactMean(n, d int64) float64 { v, _ := big.NewRat(n, d).Float64(); return v }

// reference validates every row's trace and calculates an independent exact
// rational report from the source integer-basis-point observations.
func reference(data []observation, trace pairedloss.Result) (pairedloss.Summary, error) {
	if len(trace.RowDelta) != len(data) || len(trace.Paired) != len(data) {
		return pairedloss.Summary{}, fmt.Errorf("trace length mismatch")
	}
	var actualCount, modelCount, pairs, modelLoss, baseLoss int64
	for i, x := range data {
		if x.actualValid {
			actualCount++
		}
		if x.modelValid {
			modelCount++
		}
		eligible := x.actualValid && x.modelValid
		var delta int64
		if eligible {
			pairs++
			m, b := abs(x.model-x.actual), abs(x.actual)
			modelLoss += m
			baseLoss += b
			delta = b - m
		}
		if trace.Paired[i] != eligible || math.Float64bits(trace.RowDelta[i]) != math.Float64bits(float64(delta)) {
			return pairedloss.Summary{}, fmt.Errorf("trace mismatch at %d", i)
		}
	}
	s := pairedloss.Summary{Scheduled: uint64(len(data)), ActualCount: uint64(actualCount), ModelCount: uint64(modelCount), BaselineCount: uint64(len(data)), PairedCount: uint64(pairs), CoverageDefined: actualCount > 0, LossDefined: pairs > 0}
	if s.CoverageDefined {
		s.Coverage = exactMean(pairs, actualCount)
	}
	if s.LossDefined {
		s.ModelMAE = exactMean(modelLoss, pairs)
		s.BaseMAE = exactMean(baseLoss, pairs)
		s.Gain = exactMean(baseLoss-modelLoss, pairs)
	}
	return s, nil
}

// checkSummary compares the independent numeric oracle to every scalar field;
// all outputs in this scenario are finite and zero is canonical.
func checkSummary(got, want pairedloss.Summary) error {
	if got != want || math.Float64bits(got.Gain) != math.Float64bits(want.Gain) {
		return fmt.Errorf("summary mismatch: got %+v want %+v", got, want)
	}
	return nil
}

// blockStarts returns the original starting indices of full length-L blocks
// inside the declared fold. It does not compact gaps or generate a CI.
func blockStarts(paired []bool, f span, length int) []int {
	starts := make([]int, 0, f.end-f.start)
	for i := f.start; i+length <= f.end; i++ {
		valid := true
		for j := i; j < i+length; j++ {
			valid = valid && paired[j]
		}
		if valid {
			starts = append(starts, i)
		}
	}
	return starts
}

func auditOriginalBPSFolds() error {
	const blockLength = 3
	const minimumCoverage = .95
	ctx := context.Background()
	data := []observation{
		{12, 9, true, true}, {-18, -10, true, true}, {7, 13, true, true}, {31, 18, true, true}, {-24, -17, false, true}, {4, -6, true, true},
		{-11, -5, true, false}, {20, 28, true, true}, {0, 4, true, true}, {-15, -7, true, true}, {9, 12, true, true}, {27, 15, false, true}, {-34, -19, true, true},
		{6, 10, true, true}, {-8, -12, true, true}, {16, 9, true, true}, {22, 30, true, true}, {-19, -16, true, true}, {-7, -2, true, false}, {11, 8, true, true}, {-25, -12, true, true}, {3, 1, true, true},
	}
	folds := []span{{0, 6}, {6, 13}, {13, 22}}
	rows := make([]pairedloss.Row, len(data))
	actual, model := make([]float64, len(data)), make([]float64, len(data))
	av, mv := make([]bool, len(data)), make([]bool, len(data))
	for i, x := range data {
		// Independent masks admit unavailable payloads without fabricating an observation.
		actual[i], model[i] = float64(x.actual), float64(x.model)
		av[i], mv[i] = x.actualValid, x.modelValid
		if !av[i] {
			actual[i] = math.NaN()
		}
		if !mv[i] {
			model[i] = math.Inf(1)
		}
		rows[i] = pairedloss.Row{Actual: actual[i], Model: model[i], ActualValid: av[i], ModelValid: mv[i], BaselineValid: true}
	}
	trace, err := pairedloss.ScoreZeroBaseline(ctx, actual, model, av, mv)
	if err != nil {
		return err
	}
	want, err := reference(data, trace)
	if err != nil {
		return err
	}
	if err = checkSummary(trace.Summary, want); err != nil {
		return err
	}
	report, err := pairedloss.SummarizeRows(ctx, rows)
	if err != nil {
		return err
	}
	if err = checkSummary(report, want); err != nil {
		return err
	}
	var total, serial pairedloss.Accumulator
	if err = serial.AddRows(ctx, rows); err != nil {
		return err
	}
	for i, f := range folds {
		// Simulate a worker that persists the first half before restart.
		split := f.start + (f.end-f.start)/2
		var worker, restored pairedloss.Accumulator
		if err = worker.AddRows(ctx, rows[f.start:split]); err != nil {
			return err
		}
		frame, e := worker.MarshalBinary()
		if e != nil {
			return e
		}
		if e = restored.UnmarshalBinary(frame); e != nil {
			return e
		}
		// Reject a corrupt available forecast late in a chunk and verify exact rollback.
		chunk := append([]pairedloss.Row(nil), rows[split:f.end]...)
		chunk[len(chunk)-1].Model = math.NaN()
		chunk[len(chunk)-1].ModelValid = true
		if e = restored.AddRows(ctx, chunk); !errors.Is(e, pairedloss.ErrValue) {
			return fmt.Errorf("expected invalid chunk, got %v", e)
		}
		after, e := restored.MarshalBinary()
		if e != nil {
			return e
		}
		if !bytes.Equal(frame, after) {
			return fmt.Errorf("rollback failed for fold %d", i)
		}
		if e = restored.AddRows(ctx, rows[split:f.end]); e != nil {
			return e
		}
		s, e := restored.Summary()
		if e != nil {
			return e
		}
		if e = total.Merge(&restored); e != nil {
			return e
		}
		fmt.Printf("fold=%d [%d,%d) pairs=%d gain=%+.3f bps blocks=%v\n", i, f.start, f.end, s.PairedCount, s.Gain, blockStarts(trace.Paired, f, blockLength))
	}
	pooled, err := total.Summary()
	if err != nil {
		return err
	}
	if err = checkSummary(pooled, want); err != nil {
		return err
	}
	a, err := total.MarshalBinary()
	if err != nil {
		return err
	}
	b, err := serial.MarshalBinary()
	if err != nil {
		return err
	}
	if !bytes.Equal(a, b) {
		return fmt.Errorf("exact replay mismatch")
	}
	fmt.Printf("scheduled=%d actual=%d model=%d baseline=%d paired=%d coverage=%.2f%%\n", pooled.Scheduled, pooled.ActualCount, pooled.ModelCount, pooled.BaselineCount, pooled.PairedCount, 100*pooled.Coverage)
	fmt.Printf("model=%.3f baseline=%.3f gain=%+.3f bps\n", pooled.ModelMAE, pooled.BaseMAE, pooled.Gain)
	fmt.Printf("coverage gate=%t checkpoint=%d bytes exact replay=true\n", pooled.CoverageDefined && pooled.Coverage >= minimumCoverage, len(a))
	fmt.Println("PASS pairedloss forecast audit")
	return nil
}

func run() error {
	if err := monitorRelease(context.Background()); err != nil {
		return fmt.Errorf("model monitoring: %w", err)
	}
	if err := auditOriginalCUSUM(); err != nil {
		return err
	}
	if err := auditOriginalDecimalFolds(); err != nil {
		return err
	}
	if err := auditOriginalBPSFolds(); err != nil {
		return err
	}
	fmt.Println("PASS forecast quality monitor")
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// demand slots=31 train=13 calibration=6 monitor=12 drift=3.000
// frozen gain baseline center=2.000 scale=1.000 allowance=0.5 threshold=7.0
// slot=00 origin=01-23 target=01-24 actual=257.0 candidate=257.0 persistence=254.0 gain=+3.0
// slot=01 origin=01-24 target=01-25 actual=261.0 candidate=260.0 persistence=257.0 gain=+3.0
// slot=02 origin=01-25 target=01-26 actual=263.0 candidate=264.0 persistence=261.0 gain=+1.0
// slot=03 origin=01-26 target=01-27 actual=266.0 candidate=266.0 persistence=263.0 gain=+3.0
// slot=04 origin=01-27 target=01-28 actual=264.0 candidate=NA persistence=266.0 gain=NA
// slot=05 origin=01-28 target=01-29 actual=261.0 candidate=267.0 persistence=264.0 gain=-3.0
// slot=06 origin=01-29 target=01-30 actual=259.0 candidate=264.0 persistence=261.0 gain=-3.0
// slot=07 origin=01-30 target=01-31 actual=258.0 candidate=262.0 persistence=259.0 gain=-3.0
// slot=08 origin=01-31 target=02-01 actual=261.0 candidate=261.0 persistence=258.0 gain=+3.0
// slot=09 origin=02-01 target=02-02 actual=265.0 candidate=264.0 persistence=261.0 gain=+3.0
// slot=10 origin=02-02 target=02-03 actual=267.0 candidate=268.0 persistence=265.0 gain=+1.0
// slot=11 origin=02-03 target=02-04 actual=270.0 candidate=270.0 persistence=267.0 gain=+3.0
// degradation slot=6 target=01-30 side=-1 score=9.000
// paired=11/12 coverage=91.67% modelMAE=1.727 baselineMAE=2.727 gain=+1.000 gate=false
// checkpoint bytes=586 restart next=12 exact folds=2
// bootstrap run=[0,4) draws=256 block=2 localGain=[+2.000,+3.000]
// bootstrap skip [5,6): shorter than 2
// bootstrap run=[6,12) draws=256 block=2 localGain=[-3.000,+3.000]
// bar=8 side=+1 score=6.00
// bar=12 side=-1 score=6.00
// PASS: cusum causal restart and gap isolation
// fold [0,4) checkpoint=586 bytes
// fold [4,8) checkpoint=586 bytes
// fold [8,12) checkpoint=586 bytes
// scheduled=12 paired=10 actual=11 coverage=90.91%
// model MAE=0.0110 baseline MAE=0.0220 gain=0.0110
// PASS pairedloss forecast evaluation
// fold=0 [0,6) pairs=5 gain=+6.400 bps blocks=[0 1]
// fold=1 [6,13) pairs=5 gain=+8.000 bps blocks=[7 8]
// fold=2 [13,22) pairs=8 gain=+8.250 bps blocks=[13 14 15 19]
// scheduled=22 actual=20 model=20 baseline=22 paired=18 coverage=90.00%
// model=6.778 baseline=14.444 gain=+7.667 bps
// coverage gate=false checkpoint=586 bytes exact replay=true
// PASS pairedloss forecast audit
// PASS forecast quality monitor
