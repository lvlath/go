//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Sampled event audit uses engineered telemetry, not historical executions.
// It connects first confirmed event evidence, fixed-risk chronological admission and
// paired frozen probability scoring without discarding unresolved opportunity IDs.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	fp "github.com/lvlath/go/evaluation/firstpassage"
	fs "github.com/lvlath/go/evaluation/forecastscore"
	wf "github.com/lvlath/go/evaluation/walkforward"
)

// exclusiveEnd translates an inclusive integer endpoint to a half-open boundary.
// MaxInt64 cannot be represented in this adapter, even though it is valid in firstpassage.
func exclusiveEnd(end int64) (int64, error) {
	if end == math.MaxInt64 {
		return 0, fmt.Errorf("exclusive endpoint is not representable")
	}
	return end + 1, nil
}

// run builds, admits, scores and independently reconciles the complete scheduled cohort.
// A PASS is emitted only after every expected mask, counter and metric is checked.
func run() error {
	ctx := context.Background()
	// Two frozen forecasts per episode; no outcome-dependent probability selection.
	probabilities := []float64{.75, .25, .25, .5, .5, .5, .75, .75, .75}
	temporal := make([]wf.Observation, len(probabilities))
	scores := make([]fs.BinaryRow, len(probabilities))
	var counts [fp.Pending + 1]int
	const horizonTicks = 12
	const testEnd = 260
	for i, p := range probabilities {
		origin := int64(100 + i*20)
		if i == 8 {
			// An early outcome near the cutoff must not shorten the declared risk horizon.
			origin = 250
		}
		w := fp.Window{Origin: origin, End: origin + horizonTicks, Step: 1, AsOf: 300}
		rows := make([]fp.Observation, 0, horizonTicks)
		for j := 1; j <= horizonTicks; j++ {
			if i == 5 && j == 4 {
				continue
			}
			at := origin + int64(j)
			o := fp.Observation{At: at, KnownAt: at, Valid: true}
			if j == 4 {
				switch i {
				case 0, 6, 7, 8:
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
		// Every successful result must identify one of the six enumerated outcomes.
		if r.Outcome < fp.TargetFirst || r.Outcome > fp.Pending {
			return fmt.Errorf("invalid outcome at episode %d", i)
		}
		counts[r.Outcome]++
		end, e := exclusiveEnd(w.End)
		if e != nil {
			return e
		}
		// A false mask projects zero LabelAt without erasing the diagnostic Result.
		won, labelAt, ready := r.BinaryLabel()
		a := wf.Observation{Issue: origin, HorizonEnd: end, Key: uint64(i), FeaturesReady: true, FeaturesAt: origin, LabelReady: ready, LabelAt: labelAt}
		// Independently verify the inclusive/exclusive seam and delayed proof.
		if a.HorizonEnd != origin+horizonTicks+1 || (i == 7 && a.LabelAt != 300) || (i == 8 && (!ready || !won || a.LabelAt >= testEnd || a.HorizonEnd <= testEnd)) {
			return fmt.Errorf("incorrect temporal evidence at episode %d", i)
		}
		temporal[i] = a
		scores[i] = fs.BinaryRow{Model: p, Baseline: .5, ModelValid: true, BaselineValid: true, Event: won, EventValid: ready}
	}
	// All issues are held out. One label is late; another early label overlaps the fixed risk cutoff.
	split, e := wf.Split(ctx, temporal, wf.Window{Start: 0, TrainEnd: 40, CalibrationStart: 40, CalibrationEnd: 80, TestStart: 80, TestEnd: testEnd, MaxRows: len(temporal)})
	if e != nil {
		return e
	}
	if len(split.Rows) != len(temporal) || split.Rows[7].Reason != wf.LateLabel || split.Rows[8].Reason != wf.Overlap {
		return fmt.Errorf("wrong delayed-label or risk-overlap admission")
	}
	for i, a := range split.Rows {
		scores[i].EventValid = scores[i].EventValid && a.Role == wf.Test && a.CanScore
	}
	report, e := fs.ScoreBinary(ctx, scores, 4)
	if e != nil {
		return e
	}
	// Independent fixture expectation: target, stop, timeout and second target only.
	expected := []bool{true, true, true, false, false, false, true, false, false}
	if len(report.Included) != len(expected) || report.Paired != 4 || report.Events != 2 {
		return fmt.Errorf("unexpected score counts")
	}
	for i, want := range expected {
		if report.Included[i] != want {
			return fmt.Errorf("cohort mismatch at %d", i)
		}
	}
	if counts != ([fp.Pending + 1]int{0, 4, 1, 1, 1, 1, 1}) || report.Model.Brier != .0625 || report.Baseline.Brier != .25 {
		return fmt.Errorf("unexpected audit values")
	}
	if _, e := exclusiveEnd(math.MaxInt64); e == nil {
		return fmt.Errorf("overflow not rejected")
	}
	// Retain the scheduled denominator separately from the temporally admitted scoring cohort.
	known := counts[fp.TargetFirst] + counts[fp.StopFirst] + counts[fp.Timeout]
	unknown := counts[fp.Ambiguous] + counts[fp.Censored] + counts[fp.Pending]
	if known+unknown != len(probabilities) || known != 6 || unknown != 3 {
		return fmt.Errorf("cohort reconciliation failed")
	}
	fmt.Printf("target=%d stop=%d timeout=%d ambiguous=%d censored=%d pending=%d\n", counts[fp.TargetFirst], counts[fp.StopFirst], counts[fp.Timeout], counts[fp.Ambiguous], counts[fp.Censored], counts[fp.Pending])
	fmt.Printf("known=%d unknown=%d target-rate-bounds=%d/%d..%d/%d\n", known, unknown, counts[fp.TargetFirst], known+unknown, counts[fp.TargetFirst]+unknown, known+unknown)
	fmt.Printf("late-label=%t risk-overlap=%t\n", split.Rows[7].Reason == wf.LateLabel, split.Rows[8].Reason == wf.Overlap)
	fmt.Printf("paired=%d events=%d model=%.4f baseline=%.4f\n", report.Paired, report.Events, report.Model.Brier, report.Baseline.Brier)
	fmt.Println("PASS")
	return nil
}

// main reports a failed audit to stderr and exits nonzero.
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}

// Output:
// target=4 stop=1 timeout=1 ambiguous=1 censored=1 pending=1
// known=6 unknown=3 target-rate-bounds=4/9..7/9
// late-label=true risk-overlap=true
// paired=4 events=2 model=0.0625 baseline=0.2500
// PASS
