//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This standalone evaluation audits a candidate next-day return forecast over
// disjoint chronological folds. All data are engineered basis-point targets;
// no exchange feed or published historical v10 artifact is represented.
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"os"

	"github.com/lvlath/go/pairedloss"
)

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

// run executes the evaluation, validates exact continuation and reports the
// full admitted cohort. A failed chunk or invariant never emits a PASS marker.
func run() error {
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

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// fold=0 [0,6) pairs=5 gain=+6.400 bps blocks=[0 1]
// fold=1 [6,13) pairs=5 gain=+8.000 bps blocks=[7 8]
// fold=2 [13,22) pairs=8 gain=+8.250 bps blocks=[13 14 15 19]
// scheduled=22 actual=20 model=20 baseline=22 paired=18 coverage=90.00%
// model=6.778 baseline=14.444 gain=+7.667 bps
// coverage gate=false checkpoint=586 bytes exact replay=true
// PASS pairedloss forecast audit
