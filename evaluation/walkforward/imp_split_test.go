// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test protects causal split mathematics through the public API.
// Tests use exact typed comparisons and an independent bounded calendar oracle.
package walkforward_test

import (
	"context"
	"slices"
	"sync"
	"testing"

	"github.com/lvlath/go/evaluation/walkforward"
)

// TestSplitReferenceTable covers all period boundaries and reason priorities.
// The early-stop counterexample rejects both issue-only and label-only admission.
func TestSplitReferenceTable(t *testing.T) {
	w := standardWindow()
	rows := []walkforward.Observation{
		readyRow(-1, 0, 1, 1), readyRow(2, 0, 10, 10), readyRow(2, 1, 11, 5),
		readyRow(5, 0, 8, 11), readyRow(10, 0, 11, 11), readyRow(12, 0, 13, 13),
		readyRow(19, 0, 20, 20), readyRow(20, 0, 21, 21), readyRow(21, 0, 30, 29),
		readyRow(22, 0, 24, 24), readyRow(23, 0, 31, 24), readyRow(30, 0, 31, 31),
	}
	rows[6].LabelReady, rows[6].LabelAt = false, 0
	rows[9].FeaturesAt = 23
	rows[10].FeaturesReady, rows[10].FeaturesAt = false, 0
	want := []walkforward.Admission{
		{Role: walkforward.Outside, Reason: walkforward.OutOfWindow},
		{Role: walkforward.Train, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Train, Reason: walkforward.Overlap, CanIssue: true},
		{Role: walkforward.Train, Reason: walkforward.LateLabel, CanIssue: true},
		{Role: walkforward.Outside, Reason: walkforward.Embargo},
		{Role: walkforward.Calibration, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Calibration, Reason: walkforward.MissingLabel, CanIssue: true},
		{Role: walkforward.Outside, Reason: walkforward.Embargo},
		{Role: walkforward.Test, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Test, Reason: walkforward.LateFeatures},
		{Role: walkforward.Test, Reason: walkforward.MissingFeatures},
		{Role: walkforward.Outside, Reason: walkforward.OutOfWindow},
	}
	got := mustSplit(t, rows, w)
	for i := range want {
		mustAdmission(t, got.Rows[i], want[i], i)
	}
	// Two defective selection policies demonstrably disagree with the correct outcome.
	early := rows[2]
	issueOnly := early.Issue >= w.Start && early.Issue < w.TrainEnd
	labelOnly := issueOnly && early.LabelReady && early.LabelAt <= w.TrainEnd
	if !issueOnly || !labelOnly || got.Rows[2].CanScore {
		t.Fatalf("negative control failed: issue=%t label=%t correct=%t", issueOnly, labelOnly, got.Rows[2].CanScore)
	}
}

// TestSplitExhaustiveCalendar enumerates every valid six-boundary window on [0,7].
// Each window sees all bounded issue/horizon/label combinations and feature states.
func TestSplitExhaustiveCalendar(t *testing.T) {
	rows := gridRows()
	windows := 0
	for start := int64(0); start <= 7; start++ {
		for trainEnd := start + 1; trainEnd <= 7; trainEnd++ {
			for calStart := trainEnd; calStart <= 7; calStart++ {
				for calEnd := calStart + 1; calEnd <= 7; calEnd++ {
					for testStart := calEnd; testStart <= 7; testStart++ {
						for testEnd := testStart + 1; testEnd <= 7; testEnd++ {
							w := walkforward.Window{Start: start, TrainEnd: trainEnd, CalibrationStart: calStart, CalibrationEnd: calEnd, TestStart: testStart, TestEnd: testEnd, MaxRows: len(rows)}
							got := mustSplit(t, rows, w)
							for i, row := range rows {
								want := tickOracle(row, w)
								if got.Rows[i] != want {
									t.Fatalf("window %+v row %+v: got %+v want %+v", w, row, got.Rows[i], want)
								}
							}
							windows++
						}
					}
				}
			}
		}
	}
	// Three mandatory positive intervals leave four extra ticks; stars and bars gives C(10,6)=210.
	if windows != 210 {
		t.Fatalf("enumerated %d windows, want 210", windows)
	}
	t.Logf("compared %d rows across %d windows (%d admissions)", len(rows), windows, len(rows)*windows)
}

// TestSplitCalendarShiftAndZero proves that readiness flags, not timestamp zero, carry absence.
// Translation of all known timestamps preserves the complete admission vector.
func TestSplitCalendarShiftAndZero(t *testing.T) {
	w := standardWindow()
	w.Start = -5
	rows := []walkforward.Observation{readyRow(-2, 0, 0, 0), readyRow(0, 0, 2, 1), readyRow(1, 0, 2, 2), readyRow(12, 0, 13, 13)}
	rows[2].LabelReady, rows[2].LabelAt = false, 0
	rows[3].FeaturesReady, rows[3].FeaturesAt = false, 0
	got := mustSplit(t, rows, w)
	mustAdmission(t, got.Rows[0], walkforward.Admission{Role: walkforward.Train, Reason: walkforward.Accepted, CanIssue: true, CanScore: true}, 0)
	mustAdmission(t, got.Rows[1], walkforward.Admission{Role: walkforward.Train, Reason: walkforward.Accepted, CanIssue: true, CanScore: true}, 1)
	mustAdmission(t, got.Rows[2], walkforward.Admission{Role: walkforward.Train, Reason: walkforward.MissingLabel, CanIssue: true}, 2)
	mustAdmission(t, got.Rows[3], walkforward.Admission{Role: walkforward.Calibration, Reason: walkforward.MissingFeatures}, 3)
	for _, delta := range []int64{-100, 100, 1_000_000_000} {
		shifted := slices.Clone(rows)
		for i := range shifted {
			r := &shifted[i]
			r.Issue += delta
			r.HorizonEnd += delta
			if r.FeaturesReady {
				r.FeaturesAt += delta
			}
			if r.LabelReady {
				r.LabelAt += delta
			}
		}
		v := w
		v.Start += delta
		v.TrainEnd += delta
		v.CalibrationStart += delta
		v.CalibrationEnd += delta
		v.TestStart += delta
		v.TestEnd += delta
		if shiftedResult := mustSplit(t, shifted, v); !slices.Equal(got.Rows, shiftedResult.Rows) {
			t.Fatalf("shift %d changed admission", delta)
		}
	}
}

// TestSplitFutureMutation separates immutable training from changing future label availability.
// It also proves same-row CanIssue invariance when valid horizon and label metadata change.
func TestSplitFutureMutation(t *testing.T) {
	w := standardWindow()
	rows := []walkforward.Observation{readyRow(2, 0, 10, 10), readyRow(2, 1, 11, 5), readyRow(12, 0, 14, 14), readyRow(21, 0, 24, 24), readyRow(22, 0, 23, 23)}
	before := slices.Clone(rows)
	base := mustSplit(t, rows, w)
	changed := slices.Clone(rows)
	changed[2].LabelAt = 21
	changed[3].HorizonEnd = 31
	changed[4].LabelReady, changed[4].LabelAt = false, 0
	changed = append(changed, readyRow(29, 0, 30, 30), readyRow(31, 0, 32, 32))
	for _, candidate := range [][]walkforward.Observation{changed, changed[:len(rows)], changed[:2]} {
		got := mustSplit(t, candidate, w)
		if !slices.Equal(base.Rows[:2], got.Rows[:2]) {
			t.Fatal("future suffix changed Train")
		}
		for i := 0; i < min(len(rows), len(candidate)); i++ {
			if base.Rows[i].Role != got.Rows[i].Role || base.Rows[i].CanIssue != got.Rows[i].CanIssue {
				t.Fatalf("outcome metadata changed issuance at %d", i)
			}
		}
	}
	got := mustSplit(t, changed, w)
	if got.Rows[2].Reason != walkforward.LateLabel || got.Rows[3].Reason != walkforward.Overlap || got.Rows[4].Reason != walkforward.MissingLabel {
		t.Fatal("fixture failed to change retrospective admission")
	}
	if !slices.Equal(rows, before) {
		t.Fatal("input mutated")
	}
	// Change an individual training outcome while preserving its identity and feature evidence.
	changed[0].LabelAt = 11
	individual := mustSplit(t, changed, w)
	if !individual.Rows[0].CanIssue || individual.Rows[0].CanScore {
		t.Fatal("issuance was coupled to the same row's changed label")
	}
}

// TestSplitDetachedConcurrent verifies independent buffers under concurrent read-only calls.
// Workers return artifacts rather than invoking fatal assertions from child goroutines.
func TestSplitDetachedConcurrent(t *testing.T) {
	w := standardWindow()
	rows := []walkforward.Observation{readyRow(1, 0, 2, 2), readyRow(12, 0, 13, 13), readyRow(21, 0, 22, 22)}
	want := mustSplit(t, rows, w)
	const workers = 8
	var wg sync.WaitGroup
	type outcome struct {
		result walkforward.Result
		err    error
	}
	out := make(chan outcome, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := walkforward.Split(context.Background(), rows, w)
			out <- outcome{r, err}
		}()
	}
	wg.Wait()
	close(out)
	for v := range out {
		if v.err != nil || !slices.Equal(v.result.Rows, want.Rows) {
			t.Fatalf("concurrent result %+v: %v", v.result, v.err)
		}
		v.result.Rows[0] = walkforward.Admission{}
	}
	if want.Rows[0].Reason != walkforward.Accepted || rows[0].Issue != 1 {
		t.Fatal("independent storage was mutated")
	}
}

// FuzzSplitShortGrid checks independent oracle equivalence for bounded valid metadata.
// Modulo bounds keep the reference finite and do not exercise unsafe time arithmetic.
func FuzzSplitShortGrid(f *testing.F) {
	f.Add(uint8(2), uint8(7), uint8(3), uint8(1))
	f.Add(uint8(0), uint8(0), uint8(0), uint8(0))
	f.Fuzz(func(t *testing.T, issueByte, horizonByte, labelByte, flags uint8) {
		issue := int64(issueByte%10) - 1
		row := readyRow(issue, 0, issue+1+int64(horizonByte%8), issue+1+int64(labelByte%8))
		if flags&1 == 0 {
			row.FeaturesReady, row.FeaturesAt = false, 0
		} else if flags&2 != 0 {
			row.FeaturesAt++
		}
		if flags&4 == 0 {
			row.LabelReady, row.LabelAt = false, 0
		}
		w := walkforward.Window{Start: 0, TrainEnd: 2, CalibrationStart: 3, CalibrationEnd: 5, TestStart: 6, TestEnd: 7, MaxRows: 1}
		got := mustSplit(t, []walkforward.Observation{row}, w)
		mustAdmission(t, got.Rows[0], tickOracle(row, w), 0)
	})
}

// TestSplitIssueProjectionAcrossReconciliation verifies the two-phase public workflow.
// The original feature evidence and role cannot change when the target registry is opened.
// A missing or late label and an early outcome with overlapping risk remain distinct.
func TestSplitIssueProjectionAcrossReconciliation(t *testing.T) {
	w := standardWindow()
	final := []walkforward.Observation{
		readyRow(2, 0, 10, 10), readyRow(2, 1, 11, 5),
		readyRow(5, 0, 8, 11), readyRow(10, 0, 11, 11),
		readyRow(12, 0, 13, 13), readyRow(19, 0, 20, 20),
		readyRow(20, 0, 21, 21), readyRow(21, 0, 30, 29),
		readyRow(22, 0, 24, 24), readyRow(30, 0, 31, 31),
	}
	final[5].LabelReady, final[5].LabelAt = false, 0
	final[8].FeaturesAt = 23
	// The issue snapshot cannot encode any future label or hidden timestamp.
	issue := slices.Clone(final)
	for i := range issue {
		issue[i].LabelReady, issue[i].LabelAt = false, 0
	}
	before := mustSplit(t, issue, w)
	after := mustSplit(t, final, w)
	for i, a := range before.Rows {
		if a.CanScore || a.Role != after.Rows[i].Role || a.CanIssue != after.Rows[i].CanIssue {
			t.Fatalf("row %d: issue=%+v reconciled=%+v", i, a, after.Rows[i])
		}
	}
	// Retrospective eligibility changes only on rows admitted by both maturity gates.
	for _, i := range []int{0, 4, 7} {
		if before.Rows[i].Reason != walkforward.MissingLabel || after.Rows[i].Reason != walkforward.Accepted {
			t.Fatalf("row %d did not mature as expected", i)
		}
	}
	if after.Rows[1].Reason != walkforward.Overlap || after.Rows[2].Reason != walkforward.LateLabel || after.Rows[5].Reason != walkforward.MissingLabel {
		t.Fatal("reconciliation conflated independent rejection reasons")
	}
}

// TestSplitRegularIndexBridge anchors the historical fixed-bar upper bound and its limit.
// Small engineered integer coordinates make all fixture additions representable.
// A compacted array index cannot recover physical elapsed time after missing bars.
func TestSplitRegularIndexBridge(t *testing.T) {
	const minutesPerBar = 5
	for _, h := range []int64{5, 15, 30, 60} {
		q := h / minutesPerBar
		for end := int64(20); end <= 40; end++ {
			w := walkforward.Window{Start: 0, TrainEnd: end, CalibrationStart: end, CalibrationEnd: end + 1, TestStart: end + 1, TestEnd: end + 2, MaxRows: int(end)}
			rows := make([]walkforward.Observation, int(end))
			for i := range rows {
				// An issue at the next bar boundary has a fixed exclusive maximum-risk end.
				index := int64(i)
				horizon := index + 4 + q
				rows[i] = readyRow(index+1, 0, horizon, horizon)
			}
			got := mustSplit(t, rows, w)
			for i, a := range got.Rows {
				legacy := int64(i) < end-3-q
				if (a.Role == walkforward.Train && a.CanScore) != legacy {
					t.Fatalf("h=%d end=%d i=%d: legacy=%t admission=%+v", h, end, i, legacy, a)
				}
			}
		}
	}
	// Same compacted index and row count, but different physical timestamps.
	w := standardWindow()
	regular := []int64{0, 1, 2, 3, 4, 5}
	gapped := []int64{0, 1, 2, 6, 7, 8}
	for _, tc := range []struct {
		times []int64
		want  walkforward.Reason
	}{
		{regular, walkforward.Accepted}, {gapped, walkforward.Overlap},
	} {
		rows := make([]walkforward.Observation, len(tc.times))
		for i, tick := range tc.times {
			// For h=5, the fixed real risk ends at tick+5, not array index+5.
			rows[i] = readyRow(tick+1, 0, tick+5, tick+2)
		}
		got := mustSplit(t, rows, w)
		if a := got.Rows[3]; a.Role != walkforward.Train || !a.CanIssue || a.Reason != tc.want {
			t.Fatalf("times=%v: row 3 admission=%+v, want reason=%d", tc.times, a, tc.want)
		}
	}
}
