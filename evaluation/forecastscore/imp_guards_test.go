// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test verifies admission, cancellation and detached ownership.
// Logical context checkpoints make cancellation tests independent of wall-clock timing.
package forecastscore_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// TestScoreBinaryGuardPrecedence verifies that admission never returns partial artifacts.
func TestScoreBinaryGuardPrecedence(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, stop := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer stop()
	bad := []forecastscore.BinaryRow{fullRow(.2, .5, false), fullRow(math.NaN(), .5, true)}
	for _, tc := range []struct {
		name string
		ctx  context.Context
		bins int
		want error
	}{
		{"nil", nil, 0, forecastscore.ErrNilContext}, {"canceled", ctx, 0, context.Canceled},
		{"deadline", deadline, 0, context.DeadlineExceeded}, {"negative", context.Background(), -1, forecastscore.ErrBins},
		{"zero", context.Background(), 0, forecastscore.ErrBins}, {"aboveMax", context.Background(), forecastscore.MaxBins + 1, forecastscore.ErrBins},
		{"largestInt", context.Background(), int(^uint(0) >> 1), forecastscore.ErrBins},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := forecastscore.ScoreBinary(tc.ctx, bad, tc.bins)
			mustErrorIs(t, err, tc.want)
			mustEqualResult(t, got, forecastscore.Result{})
		})
	}
}

// TestScoreBinaryFieldPrecedence covers both field branches and available unpaired failures.
func TestScoreBinaryFieldPrecedence(t *testing.T) {
	for _, tc := range []struct {
		name       string
		rows       []forecastscore.BinaryRow
		want       error
		diagnostic string
	}{
		{"modelNaNWithoutLabel", []forecastscore.BinaryRow{{Model: math.NaN(), ModelValid: true}}, forecastscore.ErrNaNInf, "forecastscore: row 0 Model: forecastscore: nonfinite probability"},
		{"baselineInfWithoutModel", []forecastscore.BinaryRow{{Baseline: math.Inf(-1), BaselineValid: true}}, forecastscore.ErrNaNInf, "forecastscore: row 0 Baseline: forecastscore: nonfinite probability"},
		{"modelPositiveInf", []forecastscore.BinaryRow{fullRow(math.Inf(1), -1, false)}, forecastscore.ErrNaNInf, "forecastscore: row 0 Model: forecastscore: nonfinite probability"},
		{"modelBeforeBaseline", []forecastscore.BinaryRow{fullRow(-math.SmallestNonzeroFloat64, math.NaN(), false)}, forecastscore.ErrProbability, "forecastscore: row 0 Model: forecastscore: probability outside unit interval"},
		{"baselineAboveOne", []forecastscore.BinaryRow{{Baseline: math.Nextafter(1, 2), BaselineValid: true}}, forecastscore.ErrProbability, "forecastscore: row 0 Baseline: forecastscore: probability outside unit interval"},
		{"rowBeforeField", []forecastscore.BinaryRow{fullRow(.1, -.1, false), fullRow(math.NaN(), .5, true)}, forecastscore.ErrProbability, "forecastscore: row 0 Baseline: forecastscore: probability outside unit interval"},
		{"laterRow", []forecastscore.BinaryRow{fullRow(.1, .1, false), {Model: math.Nextafter(1, 2), ModelValid: true}}, forecastscore.ErrProbability, "forecastscore: row 1 Model: forecastscore: probability outside unit interval"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := forecastscore.ScoreBinary(context.Background(), tc.rows, 10)
			mustErrorIs(t, err, tc.want)
			mustEqualResult(t, got, forecastscore.Result{})
			if err.Error() != tc.diagnostic {
				t.Fatalf("diagnostic: %q want %q", err, tc.diagnostic)
			}
		})
	}
}

// TestScoreBinaryEmptyAndMasked verifies non-nil empty slices and zero-cohort semantics.
func TestScoreBinaryEmptyAndMasked(t *testing.T) {
	for _, rows := range [][]forecastscore.BinaryRow{nil, {}, {{Model: math.NaN(), Baseline: math.Inf(1), Event: true}}, {{Model: .2, ModelValid: true, Baseline: -9, EventValid: true}, {Model: 9, Baseline: 0, BaselineValid: true, Event: true}}} {
		for _, bins := range []int{1, forecastscore.MaxBins} {
			got := mustScore(t, rows, bins)
			mustEqualResult(t, got, oracle(rows, bins))
			if got.Defined || got.Included == nil || got.Model.Bins == nil || got.Baseline.Bins == nil {
				t.Fatal("undefined success lost its shape")
			}
		}
	}
}

// TestScoreBinaryCancellationCheckpoints reaches each documented phase through the public API.
func TestScoreBinaryCancellationCheckpoints(t *testing.T) {
	rows := make([]forecastscore.BinaryRow, 513)
	for i := range rows {
		rows[i] = fullRow(.25, .5, i%7 == 0)
	}
	// 1 entry; 2-4 validation; 5 pre-allocation; 6-8 scan; 9-11 model bins;
	// 12-14 baseline bins; 15 final publication. No time-dependent cancellation.
	for at := 1; at <= 15; at++ {
		t.Run(fmt.Sprintf("poll_%02d", at), func(t *testing.T) {
			parent, cancel := context.WithCancel(context.Background())
			defer cancel()
			ctx := &pollContext{Context: parent, cancel: cancel, at: at}
			got, err := forecastscore.ScoreBinary(ctx, rows, 129)
			mustErrorIs(t, err, context.Canceled)
			mustEqualResult(t, got, forecastscore.Result{})
			if ctx.calls != at {
				t.Fatalf("polls=%d want %d", ctx.calls, at)
			}
		})
	}
	// Empty input still polls before allocation, both histograms, and final publication.
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	ctx := &pollContext{Context: parent, cancel: cancel, at: 4}
	got, err := forecastscore.ScoreBinary(ctx, nil, 1)
	mustErrorIs(t, err, context.Canceled)
	mustEqualResult(t, got, forecastscore.Result{})
}

// TestScoreBinaryCancellationAndBadRow checks first observed failure rather than later errors.
func TestScoreBinaryCancellationAndBadRow(t *testing.T) {
	rows := make([]forecastscore.BinaryRow, 257)
	rows[256] = fullRow(math.NaN(), 0, false)
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	ctx := &pollContext{Context: parent, cancel: cancel, at: 3}
	got, err := forecastscore.ScoreBinary(ctx, rows, 1)
	mustErrorIs(t, err, context.Canceled)
	mustEqualResult(t, got, forecastscore.Result{})
	rows[0] = fullRow(-1, 0, false)
	parent2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	ctx = &pollContext{Context: parent2, cancel: cancel2, at: 3}
	got, err = forecastscore.ScoreBinary(ctx, rows, 1)
	mustErrorIs(t, err, forecastscore.ErrProbability)
	mustEqualResult(t, got, forecastscore.Result{})
}

// TestScoreBinaryOwnership verifies input preservation and independent mutable output slices.
func TestScoreBinaryOwnership(t *testing.T) {
	rows := goldenRows()
	original := goldenRows()
	first := mustScore(t, rows, 2)
	second := mustScore(t, rows, 2)
	for i := range rows {
		a, b := rows[i], original[i]
		if math.Float64bits(a.Model) != math.Float64bits(b.Model) || math.Float64bits(a.Baseline) != math.Float64bits(b.Baseline) || a.Event != b.Event || a.ModelValid != b.ModelValid || a.BaselineValid != b.BaselineValid || a.EventValid != b.EventValid {
			t.Fatalf("input row %d changed", i)
		}
	}
	first.Model.Bins[1] = forecastscore.Bin{Count: 999}
	first.Included[0] = false
	mustEqualReport(t, first.Baseline, second.Baseline)
	first.Baseline.Bins[0] = forecastscore.Bin{Count: 777}
	rows[0] = fullRow(1, 0, true)
	mustEqualResult(t, second, oracle(original, 2))
}

// TestScoreBinaryConcurrentIndependentCalls exercises stable shared inputs under the race detector.
func TestScoreBinaryConcurrentIndependentCalls(t *testing.T) {
	rows := goldenRows()
	want := oracle(rows, 10)
	for i := 0; i < 12; i++ {
		t.Run(fmt.Sprintf("worker_%d", i), func(t *testing.T) {
			t.Parallel()
			got := mustScore(t, rows, 10)
			mustEqualResult(t, got, want)
			got.Model.Bins[0].Count++
			got.Included[0] = false
		})
	}
}

// TestResultIsNil distinguishes typed nil, an uninitialized value and successful empty output.
func TestResultIsNil(t *testing.T) {
	var typedNil *forecastscore.Result
	var nilable interface{ IsNil() bool } = typedNil
	if !nilable.IsNil() || (&forecastscore.Result{}).IsNil() {
		t.Fatal("nilability contract")
	}
	got := mustScore(t, nil, 1)
	if got.IsNil() || got.Defined {
		t.Fatal("empty success is nonnil but undefined")
	}
}
