// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage_test

import (
	"context"
	"errors"
	"math"
	"testing"

	fp "github.com/lvlath/go/evaluation/firstpassage"
)

func reject(ctx context.Context, t *testing.T, rows []fp.Observation, w fp.Window, want error) {
	t.Helper()
	r, e := fp.Evaluate(ctx, rows, w)
	if r != (fp.Result{}) || !errors.Is(e, want) {
		t.Fatalf("got %+v, %v; want zero, %v", r, e, want)
	}
}

func TestGuards(t *testing.T) {
	ctx := context.Background()
	rows, w := fixture([]int{1, 0, 0}, false)
	reject(nil, t, rows, w, fp.ErrNilContext)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	reject(cancelled, t, rows, fp.Window{}, context.Canceled)
	for _, bad := range []fp.Window{{Origin: 100, End: 130, Step: 0, AsOf: 150}, {Origin: 100, End: 130, Step: -1, AsOf: 150}, {Origin: 100, End: 131, Step: 10, AsOf: 150}, {Origin: 100, End: 100, Step: 10, AsOf: 150}, {Origin: 100, End: 130, Step: 10, AsOf: 99}} {
		reject(ctx, t, rows, bad, fp.ErrWindow)
	}
	for _, c := range []struct {
		o fp.Observation
		e error
	}{{fp.Observation{At: 100}, fp.ErrGrid}, {fp.Observation{At: 140}, fp.ErrGrid}, {fp.Observation{At: 125}, fp.ErrGrid}, {fp.Observation{At: 120}, fp.ErrOrder}, {fp.Observation{At: 130, KnownAt: 129, Target: true}, fp.ErrTime}, {fp.Observation{At: 130, KnownAt: 201}, fp.ErrTime}, {fp.Observation{At: 130, KnownAt: 130, Target: true}, fp.ErrMask}, {fp.Observation{At: 130, KnownAt: 130, Stop: true}, fp.ErrMask}} {
		rows[2] = c.o
		reject(ctx, t, rows, w, c.e)
	}
}

type logicalContext struct {
	context.Context
	calls, at int
}

func (c *logicalContext) Err() error {
	c.calls++
	if c.calls >= c.at {
		return context.Canceled
	}
	return nil
}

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

func TestExtremeGrid(t *testing.T) {
	w := fp.Window{Origin: math.MinInt64, End: math.MaxInt64, Step: 1, AsOf: math.MaxInt64}
	want := fp.Result{Outcome: fp.Pending, Index: -1, At: math.MinInt64 + 1, KnownAt: math.MinInt64}
	if got := evaluate(t, nil, w); got != want {
		t.Fatal(got)
	}
	w = fp.Window{Origin: math.MaxInt64 - 2, End: math.MaxInt64, Step: 1, AsOf: math.MaxInt64}
	rows := []fp.Observation{{At: w.Origin + 1, KnownAt: w.Origin + 1, Valid: true}, {At: w.End, KnownAt: w.End, Valid: true}}
	if got := evaluate(t, rows, w); got.Outcome != fp.Timeout || got.At != math.MaxInt64 {
		t.Fatal(got)
	}
}
