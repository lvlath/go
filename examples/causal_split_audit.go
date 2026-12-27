//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Command causal_split_audit audits a fixed-horizon industrial pressure forecast.
// All data are engineered; the feature collector and final target registry are independent.
// Run from the module root: go run ./examples/causal_split_audit.go
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/timeseries/series"
)

const (
	minuteNS      int64 = 60_000_000_000 // Shared signed time coordinate for this adapter.
	rowCount            = 30             // Original scheduled decisions, including missing feature slots.
	riskMinutes         = 2              // Fixed maximum pressure forecast horizon.
	blockLength         = 2              // Prespecified calendar-block length in one-minute slots.
	candidateRise       = 2.0            // Frozen candidate forecasts current pressure plus 2 kPa.
)

// reading is a collector observation in kPa with independently recorded arrival time.
// Its event coordinate is minute; available is the logical time the feature can be used.
type reading struct {
	minute, available int64
	pressure          float64
}

// target represents an independently reconciled maximum pressure label in kPa, through a protective
// shutdown or the predetermined risk endpoint, whichever occurs first.
// A false ready flag denotes an unavailable final target, not a measured zero.
type target struct {
	ready     bool
	available int64
	pressure  float64
}

// run performs grid admission, issue-only forecast generation, retrospective scoring
// and independent verification of a final pair and original-calendar block candidates.
// Implementation: never let post-outcome metadata enter the forecast-generation phase.
// Complexity: O(n) scan work and O(n) original-index buffers for the fixed schedule.
func run(ctx context.Context) error {
	// Synthetic data: one feature instrument with four missing one-minute slots.
	readings := []reading{
		{0, 0, 96}, {1, 1, 97}, {2, 2, 98}, {3, 3, 99}, {5, 5, 100}, {6, 6, 99}, {7, 7, 100},
		{8, 8, 101}, {9, 9, 102}, {10, 10, 103}, {11, 11, 102}, {13, 13, 101}, {14, 14, 100},
		{15, 15, 99}, {16, 16, 98}, {17, 17, 100}, {18, 18, 101}, {19, 19, 103}, {21, 21, 105},
		{22, 23, 107}, {24, 24, 108}, {25, 25, 109}, {26, 26, 110}, {27, 27, 111}, {28, 28, 112}, {29, 29, 113},
	}
	// Verify observed times on their own grid before constructing the complete schedule.
	times := make([]int64, len(readings))
	pressures := make([]float64, len(readings))
	for i, r := range readings {
		// Every engineered minute is in [0,29], so conversion is safely representable.
		times[i], pressures[i] = r.minute*minuteNS, r.pressure
	}
	grid, err := series.Validate(times, pressures, series.GridOptions{CadenceNS: minuteNS, AllowGaps: true})
	if err != nil {
		return fmt.Errorf("validate feature grid: %w", err)
	}
	// The fixture declares each missing slot explicitly; do not fill it with a value.
	var missing int64
	for _, g := range grid.Gaps {
		missing += g.MissingCount
	}
	if grid.Samples != len(readings) || len(grid.Gaps) != 4 || missing != 4 {
		return fmt.Errorf("unexpected grid metadata: %+v", grid)
	}
	fmt.Printf("feature grid observed=%d scheduled=%d missing=%d gaps=%d\n", grid.Samples, rowCount, missing, len(grid.Gaps))

	// The complete decision schedule includes missing features; labels remain unavailable here.
	rows := make([]walkforward.Observation, rowCount)
	feature := make([]float64, rowCount)
	for i := range rows {
		issue := int64(i) * minuteNS
		rows[i] = walkforward.Observation{Issue: issue, HorizonEnd: issue + riskMinutes*minuteNS}
	}
	for _, r := range readings {
		// All fixture minute indices are bounded by rowCount; preserve their original positions.
		rows[r.minute].FeaturesReady = true
		rows[r.minute].FeaturesAt = r.available * minuteNS
		feature[r.minute] = r.pressure
	}
	w := walkforward.Window{Start: 0, TrainEnd: 8 * minuteNS, CalibrationStart: 10 * minuteNS, CalibrationEnd: 16 * minuteNS, TestStart: 18 * minuteNS, TestEnd: 28 * minuteNS, MaxRows: rowCount}
	issueView, err := walkforward.Split(ctx, rows, w)
	if err != nil {
		return fmt.Errorf("issue admission: %w", err)
	}
	// These precommitted rules are not fitted on future targets. Only Role/CanIssue are read.
	forecasts := make([]pairedloss.Row, rowCount)
	for i, a := range issueView.Rows {
		if a.Role == walkforward.Test && a.CanIssue {
			forecasts[i].Model = feature[i] + candidateRise
			forecasts[i].Baseline = feature[i]
			forecasts[i].ModelValid, forecasts[i].BaselineValid = true, true
		}
	}

	// A separate reconciler publishes final maximum pressure targets after the issue phase.
	// At minute 24 the target arrives beyond the test cutoff; minute 25 is unresolved.
	// Minute 27 has an early final event, but its predetermined risk still overlaps TestEnd.
	targets := [rowCount]target{
		{true, 2, 98}, {true, 3, 99}, {true, 4, 100}, {true, 5, 101}, {true, 6, 102},
		{true, 7, 102}, {true, 8, 101}, {true, 9, 102}, {true, 10, 103}, {true, 11, 104},
		{true, 12, 105}, {true, 13, 104}, {true, 14, 103}, {true, 15, 102}, {true, 16, 101},
		{true, 17, 101}, {true, 18, 102}, {true, 19, 103}, {true, 20, 104}, {true, 21, 104},
		{true, 22, 106}, {true, 23, 108}, {true, 24, 109}, {true, 25, 110}, {true, 29, 112},
		{}, {true, 28, 114}, {true, 28, 113}, {true, 30, 114}, {true, 31, 115},
	}
	// Attach final metadata only after forecasts have been frozen; do not mutate issue-time rows.
	reconciled := append([]walkforward.Observation(nil), rows...)
	for i, t := range targets {
		reconciled[i].LabelReady = t.ready
		if t.ready {
			reconciled[i].LabelAt = t.available * minuteNS
		}
	}
	audit, err := walkforward.Split(ctx, reconciled, w)
	if err != nil {
		return fmt.Errorf("retrospective admission: %w", err)
	}
	// Preserve all test slots, even those that cannot form a pair. Forecast validity is independent.
	testRows := make([]pairedloss.Row, 0, 10)
	testMinutes := make([]int64, 0, 10)
	var issued, scored int
	for i, a := range audit.Rows {
		before := issueView.Rows[i]
		if before.Role != a.Role || before.CanIssue != a.CanIssue {
			return fmt.Errorf("future metadata changed issuance at row %d", i)
		}
		if a.Role != walkforward.Test {
			continue
		}
		pair := forecasts[i]
		if a.CanIssue {
			issued++
		}
		if a.CanScore {
			// Only an admitted matured target may become an actual in the shared cohort.
			pair.Actual, pair.ActualValid = targets[i].pressure, true
			scored++
		}
		testRows = append(testRows, pair)
		testMinutes = append(testMinutes, rows[i].Issue/minuteNS)
		fmt.Printf("test minute=%d reason=%d issue=%t score=%t\n", rows[i].Issue/minuteNS, a.Reason, a.CanIssue, a.CanScore)
	}
	if len(testRows) != 10 || issued != 7 || scored != 4 {
		return fmt.Errorf("unexpected test cohort: scheduled=%d issued=%d scored=%d", len(testRows), issued, scored)
	}
	loss, err := pairedloss.ScoreRows(ctx, testRows)
	if err != nil {
		return fmt.Errorf("paired evaluation: %w", err)
	}
	// Independent scalar witness: four known pairs produce model losses 1,1,1,2 and
	// baseline losses 3,1,3,4. The true paired mean gain is exactly 6/4 kPa.
	if !loss.LossDefined || !loss.CoverageDefined || loss.Scheduled != 10 || loss.ActualCount != 4 || loss.ModelCount != 7 || loss.BaselineCount != 7 || loss.PairedCount != 4 || loss.ModelMAE != 1.25 || loss.BaseMAE != 2.75 || loss.Gain != 1.5 || loss.Coverage != 1 || len(loss.Paired) != 10 || len(loss.RowDelta) != 10 {
		return fmt.Errorf("paired summary mismatch: %+v", loss.Summary)
	}
	last := -1
	var starts []int64
	for i, paired := range loss.Paired {
		// Independently verify that no unpaired slot acquired a loss or lost its mask.
		pair := testRows[i]
		wantPair := pair.ActualValid && pair.ModelValid && pair.BaselineValid
		if paired != wantPair || (!paired && loss.RowDelta[i] != 0) {
			return fmt.Errorf("invalid pair mask or hidden loss at test index %d", i)
		}
		if !paired {
			continue
		}
		last = i
		// A block is eligible only if every original calendar slot is paired and adjacent.
		// No resampling is performed here; never concatenate accepted indices first.
		if len(loss.Paired)-i < blockLength {
			continue
		}
		contiguous := true
		for j := 1; j < blockLength; j++ {
			if !loss.Paired[i+j] || testMinutes[i+j] != testMinutes[i+j-1]+1 {
				contiguous = false
				break
			}
		}
		if contiguous {
			starts = append(starts, testMinutes[i])
		}
	}
	if last != 8 || len(starts) != 1 || starts[0] != 18 {
		return fmt.Errorf("gap or last-pair mismatch: last=%d starts=%v", last, starts)
	}
	p := testRows[last]
	manual := math.Abs(p.Actual-p.Baseline) - math.Abs(p.Actual-p.Model)
	if testMinutes[last] != 26 || p.Actual != 114 || p.Model != 112 || p.Baseline != 110 || manual != 2 || loss.RowDelta[last] != manual {
		return fmt.Errorf("manual last pair mismatch: %+v", p)
	}
	fmt.Printf("test scheduled=%d issued=%d scored=%d paired=%d model-mae=%.2f base-mae=%.2f gain=%.2f kPa\n", len(testRows), issued, scored, loss.PairedCount, loss.ModelMAE, loss.BaseMAE, loss.Gain)
	fmt.Printf("last pair minute=%d actual=%.0f model=%.0f base=%.0f delta=%.0f kPa\n", testMinutes[last], p.Actual, p.Model, p.Baseline, manual)
	fmt.Printf("contiguous block length=%d starts=%v (no gap compaction)\n", blockLength, starts)
	fmt.Println("PASS causal_split_audit")
	return nil
}

// main reports failures with a nonzero exit code and never prints a premature PASS marker.
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// feature grid observed=26 scheduled=30 missing=4 gaps=4
// test minute=18 reason=1 issue=true score=true
// test minute=19 reason=1 issue=true score=true
// test minute=20 reason=4 issue=false score=false
// test minute=21 reason=1 issue=true score=true
// test minute=22 reason=5 issue=false score=false
// test minute=23 reason=4 issue=false score=false
// test minute=24 reason=8 issue=true score=false
// test minute=25 reason=7 issue=true score=false
// test minute=26 reason=1 issue=true score=true
// test minute=27 reason=6 issue=true score=false
// test scheduled=10 issued=7 scored=4 paired=4 model-mae=1.25 base-mae=2.75 gain=1.50 kPa
// last pair minute=26 actual=114 model=112 base=110 delta=2 kPa
// contiguous block length=2 starts=[18] (no gap compaction)
// PASS causal_split_audit
