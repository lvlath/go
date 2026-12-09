// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss_test demonstrates offline model-evaluation workflows.
// All observations are engineered, not market, utility or clinical source records.
package pairedloss_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/evaluation/pairedloss"
)

// ExampleScore audits a next-day return model against a zero-return comparator.
// Scenario: a model-risk team reviews 16 scheduled decisions after target maturity.
// Two quotes are unavailable and a model outage removes one additional observation.
// Process: align records by decision ID, retain independent masks, compare both
// losses on the same cohort and publish coverage alongside improvement. The
// release team sets its own minimum coverage; the package does not approve trades.
// All returns are decimal fractions. The fixture includes both wins and failures.
func ExampleScore() {
	ctx := context.Background()
	actual := []float64{.012, -.018, .007, .031, -.024, .004, -.011, .020, 0, -.015, .009, .027, -.034, .006, -.008, .016}
	model := []float64{.009, -.010, .013, .018, -.017, -.006, -.005, .028, .004, -.007, .012, .015, -.019, .010, -.012, .009}
	av := []bool{true, true, true, true, false, true, true, true, true, true, true, false, true, true, true, true}
	mv := []bool{true, true, true, true, true, true, false, true, true, true, true, true, true, true, true, true}
	// Explicit comparator: zero is a valid prediction, including on missing-label slots.
	baseline := make([]float64, len(actual))
	report, err := pairedloss.Score(ctx, actual, model, baseline, av, mv, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	// A zero-baseline facade avoids the explicit column on a large production batch.
	compact, err := pairedloss.ScoreZeroBaseline(ctx, actual, model, av, mv)
	if err != nil {
		fmt.Println(err)
		return
	}
	wins, losses, ties := 0, 0, 0
	for i, d := range report.RowDelta {
		if !report.Paired[i] {
			continue
		}
		switch {
		case d > 0:
			wins++
		case d < 0:
			losses++
		default:
			ties++
		}
	}
	const minimumCoverage = .95
	fmt.Printf("scheduled=%d actual=%d paired=%d coverage=%.2f%%\n", report.Scheduled, report.ActualCount, report.PairedCount, 100*report.Coverage)
	fmt.Printf("model=%.5f zero=%.5f gain=%+.5f wins/losses/ties=%d/%d/%d\n", report.ModelMAE, report.BaseMAE, report.Gain, wins, losses, ties)
	fmt.Printf("zero-facade parity=%t coverage gate=%t\n", compact.Summary == report.Summary, report.CoverageDefined && report.Coverage >= minimumCoverage)
	// Output:
	// scheduled=16 actual=14 paired=13 coverage=92.86%
	// model=0.00715 zero=0.01385 gain=+0.00669 wins/losses/ties=11/2/0
	// zero-facade parity=true coverage gate=false
}

// ExampleScore_hiddenGain is the deliberately minimal numeric audit used when
// moving a forecast service from independently rounded MAEs to exact paired gain.
// A very large common error can hide an otherwise measurable one-unit advantage.
// This is an adversarial engineering fixture, not a claim about typical returns.
// Process: compare the published metrics, then reverse the two model roles to
// verify that the sign follows the exact numerator, not the rounded display.
func ExampleScore_hiddenGain() {
	huge := math.Ldexp(1, 54)
	ctx := context.Background()
	actual, model, baseline := []float64{0, 0}, []float64{huge, 1}, []float64{huge, 2}
	r, err := pairedloss.Score(ctx, actual, model, baseline, nil, nil, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	reverse, err := pairedloss.Summarize(ctx, actual, baseline, model, nil, nil, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("equal MAE=%t display subtraction=%.1f exact gain=%+.1f reversed=%+.1f\n", r.ModelMAE == r.BaseMAE, r.BaseMAE-r.ModelMAE, r.Gain, reverse.Gain)
	// Output:
	// equal MAE=true display subtraction=0.0 exact gain=+0.5 reversed=-0.5
}

// ExampleAccumulator_Merge evaluates two disjoint energy-demand forecast folds.
// Scenario: a shadow deployment predicts hourly demand in MW against an existing
// schedule. A short peak-demand fold has larger errors than the longer normal-load
// fold; the latter also has a missing meter reading. Each worker owns its state.
// Process: commit each chunk, transfer states through a buffered channel, and
// merge in arbitrary completion order. Print per-fold diagnostics in index order
// and pool by paired count, never by an unweighted average of rounded fold gains.
func ExampleAccumulator_Merge() {
	type load struct {
		actual, model, baseline float64
		available               bool
	}
	folds := [][]load{
		{{96, 90, 94, true}, {104, 96, 102, true}, {112, 100, 108, true}, {108, 100, 106, true}},
		{{62, 61, 54, true}, {65, 67, 58, true}, {69, 66, 60, true}, {72, 70, 64, true}, {76, 75, 68, true}, {70, 68, 64, true}, {66, 64, 60, false}, {61, 63, 55, true}, {59, 58, 54, true}, {57, 56, 53, true}},
	}
	type completed struct {
		index int
		a     pairedloss.Accumulator
		err   error
	}
	ctx := context.Background()
	ch := make(chan completed, len(folds))
	for i, loads := range folds {
		go func(index int, loads []load) {
			rows := make([]pairedloss.Row, len(loads))
			for i, x := range loads {
				rows[i] = pairedloss.Row{Actual: x.actual, Model: x.model, Baseline: x.baseline, ActualValid: x.available, ModelValid: true, BaselineValid: true}
			}
			var c completed
			c.index = index
			c.err = c.a.AddRows(ctx, rows)
			ch <- c
		}(i, loads)
	}
	var total pairedloss.Accumulator
	reports := make([]pairedloss.Summary, len(folds))
	for range folds {
		c := <-ch
		if c.err != nil {
			fmt.Println(c.err)
			return
		}
		s, err := c.a.Summary()
		if err != nil {
			fmt.Println(err)
			return
		}
		reports[c.index] = s
		if err = total.Merge(&c.a); err != nil {
			fmt.Println(err)
			return
		}
	}
	for i, s := range reports {
		fmt.Printf("fold=%d pairs=%d gain=%+.3f MW\n", i, s.PairedCount, s.Gain)
	}
	s, err := total.Summary()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("pooled pairs=%d model=%.3f baseline=%.3f gain=%+.3f MW\n", s.PairedCount, s.ModelMAE, s.BaseMAE, s.Gain)
	// Output:
	// fold=0 pairs=4 gain=-6.000 MW
	// fold=1 pairs=9 gain=+5.111 MW
	// pooled pairs=13 model=3.769 baseline=5.462 gain=+1.692 MW
}

// ExampleAccumulator_UnmarshalBinary demonstrates an atomic retry of a telemetry
// evaluation chunk after a worker restart. The target is cooling demand in kW.
// Scenario: a durable source cursor identifies the first six committed readings;
// a later chunk contains a non-finite available model prediction. Reject the whole
// chunk, repair the source record outside the kernel, and retry from the same cursor.
// The checkpoint carries exact losses only; a real envelope also authenticates the
// source revision, target identity and committed cursor.
func ExampleAccumulator_UnmarshalBinary() {
	ctx := context.Background()
	y := []float64{40, 42, 45, 47, 49, 51, 53, 56, 55, 50, 46, 43}
	m := []float64{39, 43, 44, 46, 47, 52, 52, 54, 57, 49, 45, 42}
	rows := make([]pairedloss.Row, len(y))
	for i := range rows {
		rows[i] = pairedloss.Row{Actual: y[i], Model: m[i], Baseline: 45, ActualValid: true, ModelValid: true, BaselineValid: true}
	}
	const cursor = 6
	var first, resumed, whole pairedloss.Accumulator
	if err := first.AddRows(ctx, rows[:cursor]); err != nil {
		fmt.Println(err)
		return
	}
	checkpoint, err := first.MarshalBinary()
	if err != nil {
		fmt.Println(err)
		return
	}
	if err = resumed.UnmarshalBinary(checkpoint); err != nil {
		fmt.Println(err)
		return
	}
	// Do not let an invalid late record commit the earlier members of its chunk.
	chunk := append([]pairedloss.Row(nil), rows[cursor:]...)
	chunk[len(chunk)-1].Model = math.Inf(1)
	rejected := errors.Is(resumed.AddRows(ctx, chunk), pairedloss.ErrValue)
	after, err := resumed.MarshalBinary()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("checkpoint=%s bytes=%d rejected=%t unchanged=%t\n", checkpoint[:4], len(checkpoint), rejected, bytes.Equal(checkpoint, after))
	if err = resumed.AddRows(ctx, rows[cursor:]); err != nil {
		fmt.Println(err)
		return
	}
	if err = whole.AddRows(ctx, rows); err != nil {
		fmt.Println(err)
		return
	}
	replay, err := resumed.MarshalBinary()
	if err != nil {
		fmt.Println(err)
		return
	}
	reference, err := whole.MarshalBinary()
	if err != nil {
		fmt.Println(err)
		return
	}
	s, err := resumed.Summary()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("pairs=%d model=%.3f baseline=%.3f gain=%+.3f kW replay=%t\n", s.PairedCount, s.ModelMAE, s.BaseMAE, s.Gain, bytes.Equal(replay, reference))
	// Output:
	// checkpoint=PLL1 bytes=586 rejected=true unchanged=true
	// pairs=12 model=1.250 baseline=4.750 gain=+3.500 kW replay=true
}

// ExampleScoreRows_maskedBlocks prepares an hourly service-latency evaluation
// trace for fold-stratified moving-block resampling. Latency predictions and the
// incumbent forecast are in milliseconds; monitoring has two unavailable slots.
// Process: preserve the original timeline, identify full length-three blocks
// inside each predeclared fold, and exclude any crossing a missing observation.
// This prepares the sampling domain; it does not compute a confidence interval.
func ExampleScoreRows_maskedBlocks() {
	actual := []float64{120, 132, 151, 160, 158, 144, 136, 130, 125, 140, 175, 180, 168, 153, 138, 128}
	model := []float64{118, 128, 145, 155, 151, 148, 140, 128, 122, 136, 155, 168, 165, 149, 140, 126}
	rows := make([]pairedloss.Row, len(actual))
	for i := range rows {
		rows[i] = pairedloss.Row{Actual: actual[i], Model: model[i], Baseline: 140, ActualValid: i != 3, ModelValid: i != 12, BaselineValid: true}
	}
	r, err := pairedloss.ScoreRows(context.Background(), rows)
	if err != nil {
		fmt.Println(err)
		return
	}
	const blockLength = 3
	// Fold boundaries are caller-owned; even adjacent valid indices cannot cross them.
	folds := [][2]int{{0, 8}, {8, 16}}
	for f, span := range folds {
		starts := make([]int, 0, span[1]-span[0])
		for i := span[0]; i+blockLength <= span[1]; i++ {
			valid := true
			for j := i; j < i+blockLength; j++ {
				valid = valid && r.Paired[j]
			}
			if valid {
				starts = append(starts, i)
			}
		}
		fmt.Printf("fold=%d eligible starts=%v\n", f, starts)
	}
	fmt.Printf("paired=%d/%d gain=%+.3f ms (no interval inferred)\n", r.PairedCount, r.ActualCount, r.Gain)
	// Output:
	// fold=0 eligible starts=[0 4 5]
	// fold=1 eligible starts=[8 9 13]
	// paired=14/15 gain=+8.286 ms (no interval inferred)
}
