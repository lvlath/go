// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage_test exercises only the public episode-labeling contract.
// Test data and independent witnesses do not use private production helpers.
package firstpassage_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/firstpassage"
)

// TestGuards protects canonical failure categories, including defects after an early witness.
// Each failed call must publish the exact zero value and retain errors.Is classification.
func TestGuards(t *testing.T) {
	ctx := context.Background()
	rows, w := fixture([]int{1, 0, 0}, false)
	reject(nil, t, rows, w, firstpassage.ErrNilContext)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	reject(cancelled, t, rows, firstpassage.Window{}, context.Canceled)
	for _, bad := range []firstpassage.Window{{Origin: 100, End: 130, Step: 0, AsOf: 150}, {Origin: 100, End: 130, Step: -1, AsOf: 150}, {Origin: 100, End: 131, Step: 10, AsOf: 150}, {Origin: 100, End: 100, Step: 10, AsOf: 150}, {Origin: 100, End: 130, Step: 10, AsOf: 99}} {
		reject(ctx, t, rows, bad, firstpassage.ErrWindow)
	}
	for _, c := range []struct {
		o firstpassage.Observation
		e error
	}{{firstpassage.Observation{At: 100}, firstpassage.ErrGrid}, {firstpassage.Observation{At: 140}, firstpassage.ErrGrid}, {firstpassage.Observation{At: 125}, firstpassage.ErrGrid}, {firstpassage.Observation{At: 120}, firstpassage.ErrOrder}, {firstpassage.Observation{At: 130, KnownAt: 129, Target: true}, firstpassage.ErrTime}, {firstpassage.Observation{At: 130, KnownAt: 201}, firstpassage.ErrTime}, {firstpassage.Observation{At: 130, KnownAt: 130, Target: true}, firstpassage.ErrMask}, {firstpassage.Observation{At: 130, KnownAt: 130, Stop: true}, firstpassage.ErrMask}} {
		rows[2] = c.o
		reject(ctx, t, rows, w, c.e)
	}
}

// TestCancellation injects cancellation at each logical checkpoint of both passes.
// No timer or scheduler assumption is needed, including immediately before publication.
func TestCancellation(t *testing.T) {
	word := make([]int, 600)
	rows, w := fixture(word, false)
	w.AsOf = w.End
	for i := 1; i <= 10; i++ {
		c := &logicalContext{Context: context.Background(), at: i}
		reject(c, t, rows, w, context.Canceled)
	}
	for _, word = range [][]int{{1}, {2}, {3}, {4}, {5}, {0}} {
		rows, w = fixture(word, false)
		c := &logicalContext{Context: context.Background(), at: 6}
		if word[0] == 5 {
			c.at = 4
		}
		reject(c, t, rows, w, context.Canceled)
	}
}

// TestExtremeGrid anchors constant-space behavior on the full signed coordinate interval.
// A terminal MaxInt64 tick must not be advanced.
func TestExtremeGrid(t *testing.T) {
	w := firstpassage.Window{Origin: math.MinInt64, End: math.MaxInt64, Step: 1, AsOf: math.MaxInt64}
	want := firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: math.MinInt64 + 1, KnownAt: math.MinInt64}
	if got := evaluate(t, nil, w); got != want {
		t.Fatal(got)
	}
	w = firstpassage.Window{Origin: math.MaxInt64 - 2, End: math.MaxInt64, Step: 1, AsOf: math.MaxInt64}
	rows := []firstpassage.Observation{{At: w.Origin + 1, KnownAt: w.Origin + 1, Valid: true}, {At: w.End, KnownAt: w.End, Valid: true}}
	if got := evaluate(t, rows, w); got.Outcome != firstpassage.Timeout || got.At != math.MaxInt64 {
		t.Fatal(got)
	}
}

// TestGuardPrecedence checks competing defects at the same index and across indices.
// The complete structural admission pass must run even after an early gap or event.
func TestGuardPrecedence(t *testing.T) {
	ctx := context.Background()
	w := firstpassage.Window{Origin: 100, End: 160, Step: 10, AsOf: 160}
	prefix := firstpassage.Observation{At: 120, KnownAt: 120, Valid: true, Target: true}
	cases := []struct {
		name string
		row  firstpassage.Observation
		want error
	}{
		{"grid-before-order-time-mask", firstpassage.Observation{At: 115, KnownAt: 0, Target: true}, firstpassage.ErrGrid},
		{"order-before-time-mask", firstpassage.Observation{At: 110, KnownAt: 0, Stop: true}, firstpassage.ErrOrder},
		{"duplicate-before-time-mask", firstpassage.Observation{At: 120, KnownAt: 0, Target: true}, firstpassage.ErrOrder},
		{"time-before-mask", firstpassage.Observation{At: 130, KnownAt: 0, Target: true}, firstpassage.ErrTime},
		{"future-coordinate", firstpassage.Observation{At: 160, KnownAt: 160, Valid: true}, nil},
		{"mask", firstpassage.Observation{At: 130, KnownAt: 130, Target: true, Stop: true}, firstpassage.ErrMask},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			rows := []firstpassage.Observation{prefix, c.row}
			cut := w
			want := c.want
			if want == nil {
				cut.AsOf = 150
				want = firstpassage.ErrTime
			}
			reject(ctx, t, rows, cut, want)
		})
	}
	// A first-row mask defect must beat a later grid error: no global category sorting.
	reject(ctx, t, []firstpassage.Observation{{At: 110, KnownAt: 110, Stop: true}, {At: 115}}, w, firstpassage.ErrMask)
	// A deadline error is preserved just like cancellation, ahead of invalid window fields.
	expired, cancel := context.WithDeadline(ctx, time.Unix(0, 0))
	defer cancel()
	reject(expired, t, nil, firstpassage.Window{}, context.DeadlineExceeded)
}

// TestWideSteps exercises exact divisibility and advancement across the entire signed domain.
// It covers the MinInt64 complement, zero crossing and a spacing of MaxInt64 itself.
func TestWideSteps(t *testing.T) {
	w := firstpassage.Window{Origin: math.MinInt64, End: math.MaxInt64 - 1, Step: math.MaxInt64, AsOf: math.MaxInt64}
	rows := []firstpassage.Observation{
		{At: -1, KnownAt: 0, Valid: true},
		{At: math.MaxInt64 - 1, KnownAt: math.MaxInt64, Valid: true, Target: true},
	}
	want := firstpassage.Result{Outcome: firstpassage.TargetFirst, Index: 1, At: w.End, KnownAt: w.AsOf, Confirmed: 2, LabelValid: true, TargetWon: true}
	if got := evaluate(t, rows, w); got != want {
		t.Fatalf("wide step: %+v != %+v", got, want)
	}
	// A full signed distance of 2^64-1 is divisible by three but not by two.
	w = firstpassage.Window{Origin: math.MinInt64, End: math.MaxInt64, Step: 3, AsOf: math.MaxInt64}
	rows = []firstpassage.Observation{{At: w.Origin + 3, KnownAt: w.Origin + 3, Valid: true}, {At: w.End, KnownAt: w.End, Valid: true, Stop: true}}
	want = firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: w.Origin + 6, KnownAt: w.Origin + 3, Confirmed: 1}
	if got := evaluate(t, rows, w); got != want {
		t.Fatalf("full interval with sparse suffix: %+v != %+v", got, want)
	}
	rows[1].At--
	reject(context.Background(), t, rows, w, firstpassage.ErrGrid)
	w.Step = 2
	reject(context.Background(), t, nil, w, firstpassage.ErrWindow)
}

// FuzzEvaluateGrid checks arbitrary signed coordinates against an independent big.Int oracle.
// The oracle uses exact subtraction and remainder, never the production unsigned mapping.
func FuzzEvaluateGrid(f *testing.F) {
	for _, s := range [][5]int64{
		{math.MinInt64, math.MaxInt64, 1, math.MaxInt64, math.MaxInt64},
		{math.MinInt64, math.MaxInt64, 2, math.MaxInt64, 0},
		{math.MinInt64, math.MaxInt64 - 1, math.MaxInt64, math.MaxInt64, -1},
		{-11, 1, 3, 1, -8}, {-11, 1, 3, 1, 0}, {-2, 0, 2, 0, 0},
		{100, 130, 10, 105, 110}, {0, 1, 0, 1, 1}, {4, 3, 1, 4, 3},
	} {
		f.Add(s[0], s[1], s[2], s[3], s[4])
	}
	f.Fuzz(func(t *testing.T, origin, end, step, asOf, at int64) {
		w := firstpassage.Window{Origin: origin, End: end, Step: step, AsOf: asOf}
		ctx := context.Background()
		if !oracleWindow(w) {
			reject(ctx, t, nil, w, firstpassage.ErrWindow)
			return
		}
		first := origin + step // Representable because the independent oracle admitted the window.
		pending := firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: first, KnownAt: origin}
		if got := evaluate(t, nil, w); got != pending {
			t.Fatalf("empty: %+v != %+v", got, pending)
		}
		rows := []firstpassage.Observation{{At: at, KnownAt: at, Valid: true, Target: true}}
		switch {
		case !oracleOnGrid(at, w):
			reject(ctx, t, rows, w, firstpassage.ErrGrid)
		case at > asOf:
			reject(ctx, t, rows, w, firstpassage.ErrTime)
		case at == first:
			want := firstpassage.Result{Outcome: firstpassage.TargetFirst, At: at, KnownAt: at, Confirmed: 1, LabelValid: true, TargetWon: true}
			if got := evaluate(t, rows, w); got != want {
				t.Fatalf("first tick: %+v != %+v", got, want)
			}
		default:
			if got := evaluate(t, rows, w); got != pending {
				t.Fatalf("gap before supplied tick: %+v != %+v", got, pending)
			}
		}
	})
}
