//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Sampled event audit uses engineered telemetry, not historical executions.
package main

import (
	"context"
	"fmt"
	fp "github.com/lvlath/go/evaluation/firstpassage"
	fs "github.com/lvlath/go/evaluation/forecastscore"
	wf "github.com/lvlath/go/evaluation/walkforward"
	"math"
	"os"
)

func exclusiveEnd(end int64) (int64, error) {
	if end == math.MaxInt64 {
		return 0, fmt.Errorf("exclusive endpoint is not representable")
	}
	return end + 1, nil
}

func run() error {
	ctx := context.Background()
	// Two frozen forecasts per episode; no outcome-dependent probability selection.
	probabilities := []float64{.75, .25, .25, .5, .5, .5, .75, .75}
	temporal := make([]wf.Observation, len(probabilities))
	scores := make([]fs.BinaryRow, len(probabilities))
	counts := [7]int{}
	for i, p := range probabilities {
		origin := int64(100 + i*20)
		w := fp.Window{Origin: origin, End: origin + 12, Step: 1, AsOf: 300}
		rows := make([]fp.Observation, 0, 12)
		for j := 1; j <= 12; j++ {
			if i == 5 && j == 4 {
				continue
			}
			at := origin + int64(j)
			o := fp.Observation{At: at, KnownAt: at, Valid: true}
			if j == 4 {
				switch i {
				case 0, 6, 7:
					o.Target = true
				case 1:
					o.Stop = true
				case 3:
					o.Target = true
					o.Stop = true
				case 4:
					o.Valid = false
				}
			}
			if i == 7 && j == 1 {
				o.KnownAt = 300
			}
			rows = append(rows, o)
		}
		r, e := fp.Evaluate(ctx, rows, w)
		if e != nil {
			return e
		}
		counts[r.Outcome]++
		end, e := exclusiveEnd(w.End)
		if e != nil {
			return e
		}
		a := wf.Observation{Issue: origin, HorizonEnd: end, Key: uint64(i), FeaturesReady: true, FeaturesAt: origin, LabelReady: r.LabelValid}
		if r.LabelValid {
			a.LabelAt = r.KnownAt
		}
		temporal[i] = a
		scores[i] = fs.BinaryRow{Model: p, Baseline: .5, ModelValid: true, BaselineValid: true, Event: r.TargetWon, EventValid: r.LabelValid}
	}
	// All issues are held out. The last label is known only after the test cutoff.
	split, e := wf.Split(ctx, temporal, wf.Window{Start: 0, TrainEnd: 40, CalibrationStart: 40, CalibrationEnd: 80, TestStart: 80, TestEnd: 260, MaxRows: len(temporal)})
	if e != nil {
		return e
	}
	for i, a := range split.Rows {
		scores[i].EventValid = scores[i].EventValid && a.Role == wf.Test && a.CanScore
	}
	report, e := fs.ScoreBinary(ctx, scores, 4)
	if e != nil {
		return e
	}
	// Independent fixture expectation: target, stop, timeout and second target only.
	expected := []bool{true, true, true, false, false, false, true, false}
	if len(report.Included) != len(expected) || report.Paired != 4 || report.Events != 2 {
		return fmt.Errorf("unexpected score counts")
	}
	for i, want := range expected {
		if report.Included[i] != want {
			return fmt.Errorf("cohort mismatch at %d", i)
		}
	}
	if counts != ([7]int{0, 3, 1, 1, 1, 1, 1}) || report.Model.Brier != .0625 || report.Baseline.Brier != .25 {
		return fmt.Errorf("unexpected audit values")
	}
	if _, e := exclusiveEnd(math.MaxInt64); e == nil {
		return fmt.Errorf("overflow not rejected")
	}
	fmt.Printf("target=%d stop=%d timeout=%d ambiguous=%d censored=%d pending=%d\n", counts[1], counts[2], counts[3], counts[4], counts[5], counts[6])
	fmt.Printf("paired=%d events=%d model=%.4f baseline=%.4f\n", report.Paired, report.Events, report.Model.Brier, report.Baseline.Brier)
	fmt.Println("PASS")
	return nil
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}

// Output:
// target=3 stop=1 timeout=1 ambiguous=1 censored=1 pending=1
// paired=4 events=2 model=0.0625 baseline=0.2500
// PASS
