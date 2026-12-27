// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test verifies validation, cancellation and publication boundaries.
// Tests use only the public API, including for typed-nil and extreme-coordinate cases.
package walkforward_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/walkforward"
)

// TestSplitValidationPrecedence tests outer guards and each individual window inequality.
// Malformed observations deliberately compete with these earlier checks.
func TestSplitValidationPrecedence(t *testing.T) {
	bad := []walkforward.Observation{{}}
	w := standardWindow()
	got, err := walkforward.Split(nil, bad, walkforward.Window{})
	mustFail(t, got, err, walkforward.ErrNilContext)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	got, err = walkforward.Split(ctx, bad, walkforward.Window{})
	mustFail(t, got, err, context.Canceled)
	// An already expired deadline is deterministic and retains its distinct error root.
	deadline, done := context.WithDeadline(context.Background(), time.Time{})
	defer done()
	got, err = walkforward.Split(deadline, bad, walkforward.Window{})
	mustFail(t, got, err, context.DeadlineExceeded)
	for _, tc := range []struct {
		name   string
		mutate func(*walkforward.Window)
	}{
		{"empty_train", func(v *walkforward.Window) { v.Start = v.TrainEnd }},
		{"reverse_train", func(v *walkforward.Window) { v.Start = v.TrainEnd + 1 }},
		{"train_overlap", func(v *walkforward.Window) { v.CalibrationStart = v.TrainEnd - 1 }},
		{"empty_cal", func(v *walkforward.Window) { v.CalibrationEnd = v.CalibrationStart }},
		{"cal_overlap", func(v *walkforward.Window) { v.TestStart = v.CalibrationEnd - 1 }},
		{"empty_test", func(v *walkforward.Window) { v.TestEnd = v.TestStart }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := w
			v.MaxRows = 0
			tc.mutate(&v)
			r, e := walkforward.Split(context.Background(), bad, v)
			mustFail(t, r, e, walkforward.ErrWindow)
		})
	}
	for _, limit := range []int{-1, 0, 1} {
		v := w
		v.MaxRows = limit
		// Two malformed rows ensure row traversal would fail if the budget were ignored.
		r, e := walkforward.Split(context.Background(), append(bad, bad...), v)
		mustFail(t, r, e, walkforward.ErrLimit)
	}
	w.MaxRows = 1
	if got := mustSplit(t, []walkforward.Observation{readyRow(1, 0, 2, 2)}, w); len(got.Rows) != 1 {
		t.Fatal("exact row budget rejected")
	}
}

// TestSplitRowErrors covers identity, both hidden timestamps and strict temporal laws.
// It also checks that errors outside the decision window cannot be silently discarded.
func TestSplitRowErrors(t *testing.T) {
	w := standardWindow()
	for _, tc := range []struct {
		name string
		rows []walkforward.Observation
		want error
	}{
		{"duplicate", []walkforward.Observation{readyRow(2, 0, 3, 3), readyRow(2, 0, 4, 4)}, walkforward.ErrOrder},
		{"key_reversal", []walkforward.Observation{readyRow(2, 9, 3, 3), readyRow(2, 8, 4, 4)}, walkforward.ErrOrder},
		{"issue_reversal", []walkforward.Observation{readyRow(3, 0, 4, 4), readyRow(2, math.MaxUint64, 4, 4)}, walkforward.ErrOrder},
		{"hidden_feature", []walkforward.Observation{{Issue: 2, HorizonEnd: 3, FeaturesAt: -1}}, walkforward.ErrMask},
		{"hidden_label", []walkforward.Observation{{Issue: 2, HorizonEnd: 3, LabelAt: 3}}, walkforward.ErrMask},
		{"horizon_equal", []walkforward.Observation{readyRow(2, 0, 2, 3)}, walkforward.ErrTime},
		{"horizon_before", []walkforward.Observation{readyRow(2, 0, 1, 3)}, walkforward.ErrTime},
		{"label_equal", []walkforward.Observation{readyRow(2, 0, 3, 2)}, walkforward.ErrTime},
		{"label_before", []walkforward.Observation{readyRow(2, 0, 3, 1)}, walkforward.ErrTime},
		{"outside_after", []walkforward.Observation{readyRow(2, 0, 3, 3), readyRow(31, 0, 31, 32)}, walkforward.ErrTime},
		{"outside_before", []walkforward.Observation{{Issue: -2, HorizonEnd: -1, FeaturesAt: -3}}, walkforward.ErrMask},
		{"order_before_mask_time", []walkforward.Observation{readyRow(2, 0, 3, 3), {Issue: 2, Key: 0, HorizonEnd: 1, LabelAt: 4}}, walkforward.ErrOrder},
		{"mask_before_time", []walkforward.Observation{{Issue: 2, HorizonEnd: 1, FeaturesAt: 1}}, walkforward.ErrMask},
		{"first_row_wins", []walkforward.Observation{readyRow(2, 0, 2, 3), readyRow(1, 0, 2, 2)}, walkforward.ErrTime},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := walkforward.Split(context.Background(), tc.rows, w)
			mustFail(t, got, err, tc.want)
		})
	}
	// A wrapped row error identifies the original index as a diagnostic, not a category.
	_, err := walkforward.Split(context.Background(), []walkforward.Observation{readyRow(1, 0, 2, 2), readyRow(31, 0, 31, 32)}, w)
	mustErrorIs(t, err, walkforward.ErrTime)
	if err.Error() != "walkforward: row 1: walkforward: inconsistent times" {
		t.Fatalf("missing original-index diagnostic: %v", err)
	}
}

// TestSplitExtremeCoordinates protects signed endpoints and group keys without adding one.
// The schedule spans almost the full int64 domain with adjacent intervals.
func TestSplitExtremeCoordinates(t *testing.T) {
	w := walkforward.Window{Start: math.MinInt64, TrainEnd: -1, CalibrationStart: -1, CalibrationEnd: 0, TestStart: 0, TestEnd: math.MaxInt64, MaxRows: 8}
	rows := []walkforward.Observation{
		readyRow(math.MinInt64, 0, -1, -1),
		readyRow(math.MinInt64, math.MaxUint64, math.MaxInt64, -1),
		readyRow(-1, 0, 0, 0),
		readyRow(0, 0, math.MaxInt64, math.MaxInt64),
		readyRow(math.MaxInt64-1, 0, math.MaxInt64, math.MaxInt64),
	}
	got := mustSplit(t, rows, w)
	want := []walkforward.Admission{
		{Role: walkforward.Train, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Train, Reason: walkforward.Overlap, CanIssue: true},
		{Role: walkforward.Calibration, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Test, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
		{Role: walkforward.Test, Reason: walkforward.Accepted, CanIssue: true, CanScore: true},
	}
	for i := range want {
		mustAdmission(t, got.Rows[i], want[i], i)
	}
	// No representable horizon follows MaxInt64, even for an exterior row.
	r, err := walkforward.Split(context.Background(), append(rows, readyRow(math.MaxInt64, 0, math.MaxInt64, math.MaxInt64)), w)
	mustFail(t, r, err, walkforward.ErrTime)
}

// TestSplitCancellationCheckpoints verifies every poll for 513 rows and empty input.
// Cancellation on the second classification block discards a genuinely filled prefix.
func TestSplitCancellationCheckpoints(t *testing.T) {
	const count = 513
	rows := make([]walkforward.Observation, count)
	for i := range rows {
		rows[i] = readyRow(1, uint64(i), 2, 2)
	}
	w := standardWindow()
	w.MaxRows = count
	// Entry, validation 0/256/512, preallocation, classification 0/256/512, publication.
	const polls = 9
	for stop := 1; stop <= polls; stop++ {
		ctx := newPollContext(t, stop)
		got, err := walkforward.Split(ctx, rows, w)
		mustFail(t, got, err, context.Canceled)
		if ctx.calls != stop {
			t.Fatalf("stop %d: observed %d polls", stop, ctx.calls)
		}
	}
	ctx := newPollContext(t, polls+1)
	got, err := walkforward.Split(ctx, rows, w)
	if err != nil || len(got.Rows) != count || ctx.calls != polls {
		t.Fatalf("unexpected successful poll sequence: %d rows, %d polls, %v", len(got.Rows), ctx.calls, err)
	}
	// A malformed row observed before the next poll cannot be replaced by later cancellation.
	rows[1].HorizonEnd = rows[1].Issue
	ctx = newPollContext(t, 3)
	got, err = walkforward.Split(ctx, rows, w)
	mustFail(t, got, err, walkforward.ErrTime)
	if ctx.calls != 2 {
		t.Fatalf("error performed an additional context poll: %d", ctx.calls)
	}
	// Empty input has entry, allocation and publication polls, but no row polls.
	for stop := 1; stop <= 3; stop++ {
		ctx := newPollContext(t, stop)
		got, err := walkforward.Split(ctx, nil, w)
		mustFail(t, got, err, context.Canceled)
	}
}

// TestSplitEmptyAndNilability distinguishes absent pointers, errors and valid empty results.
// IsNil satisfies the structural interface without interpreting any public result field.
func TestSplitEmptyAndNilability(t *testing.T) {
	w := standardWindow()
	for _, rows := range [][]walkforward.Observation{nil, {}} {
		got := mustSplit(t, rows, w)
		if got.IsNil() || len(got.Rows) != 0 {
			t.Fatal("valid empty result misclassified")
		}
	}
	var p *walkforward.Result
	var v interface{ IsNil() bool } = p
	if v == nil || !v.IsNil() || !p.IsNil() {
		t.Fatal("typed nil pointer not recognized")
	}
	zero := &walkforward.Result{}
	if zero.IsNil() {
		t.Fatal("zero value is a non-nil pointer")
	}
	v = zero
	if v.IsNil() {
		t.Fatal("interface incorrectly inferred nil from fields")
	}
}
