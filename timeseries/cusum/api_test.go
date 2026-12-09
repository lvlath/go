// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public structured and chunk-oriented facades.
// AI-Hints: compare the complete continuation, not only the last reported alarm.

package cusum_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/timeseries/cusum"
)

// TestAnalyze_ProjectionAndOwnership verifies that the structured result and the legacy
// event-only facade expose the identical mathematical trajectory without retaining caller memory.
func TestAnalyze_ProjectionAndOwnership(t *testing.T) {
	ctx := context.Background()
	x, valid := marketFixture(512)
	originalX, originalValid := marketFixture(512)
	opts := goldenOptions()
	stream := newStream(t, opts)
	want := replay(t, stream, x, valid)
	result, err := cusum.Analyze(ctx, x, valid, opts)
	mustErrorIs(t, err, nil)
	if result.IsNil() {
		t.Fatal("successful result is nil")
	}
	assertEvents(t, result.Events, want)
	assertEvents(t, mustDetect(t, x, valid, opts), result.Events)
	assertState(t, result.Final, stream.Snapshot())
	for i := range x {
		if math.Float64bits(x[i]) != math.Float64bits(originalX[i]) || valid[i] != originalValid[i] {
			t.Fatalf("caller input changed at %d", i)
		}
	}
	if len(result.Events) == 0 {
		t.Fatal("fixture must include crossings")
	}
	// Modify the input and a detached artifact after publication; neither may affect the stream.
	x[0], valid[0] = 999, !valid[0]
	result.Events[0].Score = -999
	result.Final.Positive = -1
	assertState(t, stream.Snapshot(), mustAnalyze(t, originalX, originalValid, opts).Final)
	assertEvents(t, mustDetect(t, originalX, originalValid, opts), want)
}

// TestAnalyze_AdmissionPrecedence tests the actual structured entry points rather than
// assuming that a shared implementation guarantees the public error surface.
func TestAnalyze_AdmissionPrecedence(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	defer stop()
	for _, c := range []struct {
		name string
		ctx  context.Context
		x    []float64
		mask []bool
		opts cusum.Options
		want error
	}{
		{"nil context first", nil, []float64{math.NaN()}, []bool{}, cusum.Options{}, cusum.ErrInput},
		{"cancellation first", canceled, nil, []bool{true}, cusum.Options{}, context.Canceled},
		{"deadline first", expired, nil, []bool{true}, cusum.Options{}, context.DeadlineExceeded},
		{"options before shape", ctx, []float64{math.NaN()}, []bool{}, cusum.Options{}, cusum.ErrOption},
		{"shape before payload", ctx, []float64{math.NaN()}, []bool{}, goldenOptions(), cusum.ErrShape},
		{"late invalid value", ctx, []float64{4, math.NaN()}, nil, goldenOptions(), cusum.ErrValue},
		{"range before later NaN", ctx, []float64{math.MaxFloat64, math.NaN()}, nil, cusum.Options{Scale: math.SmallestNonzeroFloat64, Threshold: 1}, cusum.ErrRange},
	} {
		t.Run(c.name, func(t *testing.T) {
			result, err := cusum.Analyze(c.ctx, c.x, c.mask, c.opts)
			mustErrorIs(t, err, c.want)
			if !result.IsNil() {
				t.Fatal("failed call published a partial artifact", result)
			}
		})
	}
	for _, mask := range [][]bool{nil, {}} {
		result := mustAnalyze(t, nil, mask, goldenOptions())
		assertEvents(t, result.Events, nil)
		assertState(t, result.Final, newStream(t, goldenOptions()).Snapshot())
	}
}

// TestAnalyzeStandardized_ExactProjection checks identity normalization, not an implicit fit.
func TestAnalyzeStandardized_ExactProjection(t *testing.T) {
	ctx := context.Background()
	x, valid := marketFixture(275)
	want := mustAnalyze(t, x, valid, goldenOptions())
	got, err := cusum.AnalyzeStandardized(ctx, x, valid, goldenOptions().Allowance, goldenOptions().Threshold)
	mustErrorIs(t, err, nil)
	assertEvents(t, got.Events, want.Events)
	assertState(t, got.Final, want.Final)
	got, err = cusum.AnalyzeStandardized(ctx, x, []bool{}, -1, 0)
	mustErrorIs(t, err, cusum.ErrOption)
	if !got.IsNil() {
		t.Fatal("invalid standardized configuration published result")
	}
}

// TestResult_NilableAndClone tests typed-nil behavior and detached slice ownership.
// The interface is structurally identical to core.Nilable and needs no core dependency.
func TestResult_NilableAndClone(t *testing.T) {
	var nilResult *cusum.Result
	var boxed interface{ IsNil() bool } = nilResult
	mustNilState(t, boxed, true, "typed-nil interface")
	mustNilState(t, nil, true, "nil interface")
	mustNilState(t, (*cusum.Stream)(nil), true, "nil stream pointer")
	mustNilState(t, []cusum.Event(nil), true, "nil event slice")
	mustNilState(t, cusum.Event{}, false, "zero value event is not a nil carrier")
	if boxed == nil || !boxed.IsNil() || nilResult.Clone() != nil {
		t.Fatal("typed nil must remain nil through the Nilable contract and Clone")
	}
	zero := (&cusum.Result{}).Clone()
	if zero.IsNil() || zero.Events != nil {
		t.Fatal("Clone must preserve a manually created nil slice", zero)
	}
	quiet := mustAnalyze(t, nil, nil, goldenOptions()).Clone()
	assertEvents(t, quiet.Events, nil)
	result := mustAnalyze(t, goldenSeries(), nil, goldenOptions())
	clone := result.Clone()
	assertEvents(t, clone.Events, result.Events)
	assertState(t, clone.Final, result.Final)
	clone.Events[0].Index = 999
	clone.Events[0].Score = -1
	clone.Final.Options.Scale = 0
	if result.Events[0].Index == 999 || result.Events[0].Score == -1 || result.Final.Options.Scale == 0 {
		t.Fatal("clone shares storage with source")
	}
	if got := testing.AllocsPerRun(1000, func() {
		if !boxed.IsNil() {
			t.Fatal("not nil")
		}
	}); got != 0 {
		t.Fatalf("IsNil allocated %g times", got)
	}
}

// TestPushBatch_EverySplit compares every possible chunk boundary with an uninterrupted scan.
// Gaps, nonzero final accumulators, absolute indices, and threshold crossings all survive splitting.
func TestPushBatch_EverySplit(t *testing.T) {
	ctx := context.Background()
	x, valid := marketFixture(160)
	o := goldenOptions()
	want := mustAnalyze(t, x, valid, o)
	for cut := 0; cut <= len(x); cut++ {
		s := newStream(t, o)
		first, err := s.PushBatch(ctx, x[:cut], valid[:cut])
		mustErrorIs(t, err, nil)
		assertState(t, first.Final, s.Snapshot())
		resumed, err := cusum.NewFromState(first.Final)
		mustErrorIs(t, err, nil)
		second, err := resumed.PushBatch(ctx, x[cut:], valid[cut:])
		mustErrorIs(t, err, nil)
		joined := append(first.Clone().Events, second.Events...)
		assertEvents(t, joined, want.Events)
		assertState(t, second.Final, want.Final)
		assertState(t, resumed.Snapshot(), want.Final)
		// A successful artifact must remain detached from the live stream.
		second.Final.Next = -1
		assertState(t, resumed.Snapshot(), want.Final)
	}
}

// TestPushBatch_AtomicFailure anchors rollback after earlier rows already emitted events.
func TestPushBatch_AtomicFailure(t *testing.T) {
	ctx := context.Background()
	s := newStream(t, goldenOptions())
	replay(t, s, []float64{1, 2}, nil)
	before := s.Snapshot()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	cases := []struct {
		ctx  context.Context
		x    []float64
		mask []bool
		want error
	}{
		{nil, nil, nil, cusum.ErrInput},
		{canceled, []float64{math.NaN()}, []bool{}, context.Canceled},
		{ctx, []float64{math.NaN()}, []bool{}, cusum.ErrShape},
		{ctx, []float64{2, -4, math.NaN()}, nil, cusum.ErrValue},
	}
	for _, c := range cases {
		got, err := s.PushBatch(c.ctx, c.x, c.mask)
		mustErrorIs(t, err, c.want)
		if !got.IsNil() {
			t.Fatal("partial chunk result", got)
		}
		assertState(t, s.Snapshot(), before)
	}
	for _, receiver := range []*cusum.Stream{nil, {}} {
		got, err := receiver.PushBatch(ctx, nil, nil)
		mustErrorIs(t, err, cusum.ErrInput)
		if !got.IsNil() {
			t.Fatal(got)
		}
		got, err = receiver.PushBatch(canceled, nil, nil)
		mustErrorIs(t, err, context.Canceled)
		if !got.IsNil() {
			t.Fatal(got)
		}
	}
	for _, n := range []int{2, 513} {
		base, stop := context.WithCancel(ctx)
		// n=2 cancels at final publication; n=513 cancels at the first periodic poll.
		logical := &pollContext{Context: base, cancel: stop, at: 2}
		x := make([]float64, n)
		for i := range x {
			x[i] = 4
		}
		got, err := s.PushBatch(logical, x, nil)
		stop()
		mustErrorIs(t, err, context.Canceled)
		if !got.IsNil() {
			t.Fatal(got)
		}
		assertState(t, s.Snapshot(), before)
	}
	corrected := []float64{2, -4, 1}
	got, err := s.PushBatch(ctx, corrected, nil)
	mustErrorIs(t, err, nil)
	reference, err := cusum.NewFromState(before)
	mustErrorIs(t, err, nil)
	assertEvents(t, got.Events, replay(t, reference, corrected, nil))
	assertState(t, got.Final, reference.Snapshot())
}

// TestPushBatch_ExhaustionAndNumericRollback verifies failure even after accepted local rows.
func TestPushBatch_ExhaustionAndNumericRollback(t *testing.T) {
	ctx := context.Background()
	s := newStream(t, goldenOptions())
	st := s.Snapshot()
	st.Next = math.MaxInt64 - 1
	mustErrorIs(t, s.Restore(st), nil)
	got, err := s.PushBatch(ctx, []float64{4, math.NaN()}, []bool{true, false})
	mustErrorIs(t, err, cusum.ErrRange)
	if !got.IsNil() {
		t.Fatal(got)
	}
	assertState(t, s.Snapshot(), st)
	got, err = s.PushBatch(ctx, []float64{4}, nil)
	mustErrorIs(t, err, nil)
	assertEvents(t, got.Events, []cusum.Event{{Index: math.MaxInt64 - 1, Side: cusum.Up, Score: 3.5}})
	got, err = s.PushBatch(ctx, nil, nil)
	mustErrorIs(t, err, nil)
	assertEvents(t, got.Events, nil)
	assertState(t, got.Final, s.Snapshot())
	if got.Final.Next != math.MaxInt64 {
		t.Fatal(got.Final)
	}
	// The first row triggers an event, but a later normalization overflow invalidates the whole chunk.
	s = newStream(t, cusum.Options{Scale: math.SmallestNonzeroFloat64, Threshold: 1})
	st = s.Snapshot()
	got, err = s.PushBatch(ctx, []float64{math.SmallestNonzeroFloat64, math.MaxFloat64}, nil)
	mustErrorIs(t, err, cusum.ErrRange)
	if !got.IsNil() {
		t.Fatal(got)
	}
	assertState(t, s.Snapshot(), st)
}

// TestNewFromState_Admission validates every saved field, including signed-zero canonicalization.
func TestNewFromState_Admission(t *testing.T) {
	negativeZero := math.Copysign(0, -1)
	st := newStream(t, goldenOptions()).Snapshot()
	st.Options.Center, st.Positive, st.Negative = negativeZero, negativeZero, negativeZero
	s, err := cusum.NewFromState(st)
	mustErrorIs(t, err, nil)
	assertState(t, s.Snapshot(), newStream(t, goldenOptions()).Snapshot())
	for _, edit := range []func(*cusum.State){
		func(s *cusum.State) { s.Version = 0 },
		func(s *cusum.State) { s.Options.Center = math.NaN() },
		func(s *cusum.State) { s.Options.Scale = 0 },
		func(s *cusum.State) { s.Next = -1 },
		func(s *cusum.State) { s.Positive = 1 },
		func(s *cusum.State) { s.Negative = math.Inf(1) },
		func(s *cusum.State) { s.Negative = s.Options.Threshold },
	} {
		bad := st
		edit(&bad)
		got, err := cusum.NewFromState(bad)
		mustErrorIs(t, err, cusum.ErrState)
		if got != nil {
			t.Fatal("invalid record published stream")
		}
	}
}
