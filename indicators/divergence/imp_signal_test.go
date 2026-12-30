// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence_test verifies numeric admission, error precedence and strict comparisons.
// Logical cancellation is exercised through the public context contract, without timing assumptions.
package divergence_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/timeseries/pivots"
)

// TestWrongKind checks individual validity before ordering and all nonfinite event values.
func TestWrongKind(t *testing.T) {
	o := policy()
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		p    divergence.Point
	}{{"zero-kind", point(0, 3, 4, 4, 0)}, {"foreign-kind", point(99, 3, 4, 4, 0)}, {"negative-index", point(pivots.Peak, -1, 0, 0, 0)}, {"equal-confirmation", point(pivots.Peak, 3, 3, 4, 0)}, {"early-delivery", point(pivots.Peak, 3, 4, 3, 0)}, {"nan", peak(3, math.NaN())}, {"positive-infinity", peak(3, math.Inf(1))}, {"negative-infinity", peak(3, math.Inf(-1))}} {
		t.Run(tc.name, func(t *testing.T) {
			rows := []divergence.Point{peak(5, 1), tc.p}
			mustFail(ctx, t, rows, nil, o, divergence.ErrEvent)
			mustFail(ctx, t, nil, rows, o, divergence.ErrEvent)
		})
	}
}

// TestErrorPrecedence exercises context, options, count admission, price/feature order and late invalid data.
func TestErrorPrecedence(t *testing.T) {
	ctx := context.Background()
	o := policy()
	bad := []divergence.Point{{}}
	mustFail(nil, t, bad, bad, divergence.Options{}, divergence.ErrNilContext)
	c, cancel := context.WithCancel(ctx)
	cancel()
	mustFail(c, t, bad, bad, divergence.Options{}, context.Canceled)
	d, stop := context.WithDeadline(ctx, time.Time{})
	defer stop()
	mustFail(d, t, bad, bad, divergence.Options{}, context.DeadlineExceeded)
	for _, mutate := range []func(*divergence.Options){func(o *divergence.Options) { o.MaxLag = -1 }, func(o *divergence.Options) { o.MaxSpan = 0 }, func(o *divergence.Options) { o.MaxSpan = -1 }, func(o *divergence.Options) { o.MaxPoints = 0 }, func(o *divergence.Options) { o.MaxPoints = -1 }, func(o *divergence.Options) { o.MinPriceMove = -1 }, func(o *divergence.Options) { o.MinFeatureMove = -1 }, func(o *divergence.Options) { o.MinPriceMove = math.NaN() }, func(o *divergence.Options) { o.MinFeatureMove = math.NaN() }, func(o *divergence.Options) { o.MinPriceMove = math.Inf(1) }, func(o *divergence.Options) { o.MinFeatureMove = math.Inf(-1) }} {
		invalid := o
		mutate(&invalid)
		mustFail(ctx, t, bad, bad, invalid, divergence.ErrOptions)
	}
	limited := o
	limited.MaxPoints = 1
	mustFail(ctx, t, append(bad, bad...), nil, limited, divergence.ErrBudget)
	mustFail(ctx, t, bad, bad, limited, divergence.ErrBudget)
	mustCounts(t, mustMatch(t, []divergence.Point{peak(1, 0)}, nil, limited), 0, 0, 1)
	for _, rows := range [][]divergence.Point{{peak(3, 1), point(pivots.Peak, 3, 5, 5, 2)}, {point(pivots.Peak, 2, 7, 8, 1), point(pivots.Peak, 4, 7, 9, 2)}, {point(pivots.Peak, 2, 7, 10, 1), point(pivots.Peak, 4, 8, 9, 2)}, {peak(4, 1), peak(3, 2)}} {
		mustFail(ctx, t, rows, bad, o, divergence.ErrOrder)
		mustFail(ctx, t, nil, rows, o, divergence.ErrOrder)
		mustFail(ctx, t, bad, rows, o, divergence.ErrEvent)
	}
	// Full validation precedes a numeric overflow in an earlier admissible comparison.
	p := []divergence.Point{peak(2, -math.MaxFloat64), peak(4, math.MaxFloat64), {}}
	f := []divergence.Point{peak(2, 3), peak(4, 1)}
	mustFail(ctx, t, p, f, o, divergence.ErrEvent)
	mustFail(ctx, t, p[:2], append(f, divergence.Point{}), o, divergence.ErrEvent)
}

// TestMaxFloatDifference checks both overflow signs, both numeric domains and the span gate.
func TestMaxFloatDifference(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	ctx := context.Background()
	m := math.MaxFloat64
	for _, tc := range []struct{ a, b, c, d float64 }{{-m, m, 3, 1}, {m, -m, 3, 1}, {1, 1, -m, m}, {1, 1, m, -m}, {-m, m, m, -m}} {
		p := []divergence.Point{peak(2, tc.a), peak(4, tc.b)}
		f := []divergence.Point{peak(2, tc.c), peak(4, tc.d)}
		mustFail(ctx, t, p, f, o, divergence.ErrRange)
		short := o
		short.MaxSpan = 1
		mustCounts(t, mustMatch(t, p, f, short), 2, 0, 0)
	}
	// A preceding valid witness must not escape if a later comparison overflows.
	p := []divergence.Point{peak(2, -m), peak(4, -m/2), peak(6, m)}
	f := []divergence.Point{peak(2, 10), peak(4, 5), peak(6, 0)}
	mustFail(ctx, t, p, f, o, divergence.ErrRange)
	// The finite extreme itself is legal; the numeric domain concerns the rounded difference.
	mustCounts(t, mustMatch(t, []divergence.Point{peak(2, 0), peak(4, m)}, []divergence.Point{peak(2, m), peak(4, 0)}, o), 2, 1, 0)
}

// TestStrictThresholds tests both signed thresholds, equality, adjacent float64 values and zero moves.
func TestStrictThresholds(t *testing.T) {
	for _, k := range []pivots.Kind{pivots.Peak, pivots.Trough} {
		for _, tc := range []struct {
			dp, df, tp, tf float64
			events         int
		}{{1, 3, 1, 2, 0}, {2, 2, 1, 2, 0}, {math.Nextafter(1, 2), math.Nextafter(2, 3), 1, 2, 1}, {math.Nextafter(1, 0), 3, 1, 2, 0}, {2, math.Nextafter(2, 0), 1, 2, 0}, {0, 3, 0, 0, 0}, {2, 0, 0, 0, 0}, {math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, 0, 0, 1}, {-1, 3, 0, 0, 0}, {2, -3, 0, 0, 0}} {
			dp, df := tc.dp, -tc.df
			if k == pivots.Trough {
				dp, df = -dp, -df
			}
			o := policy()
			o.MaxLag = 0
			o.MinPriceMove = tc.tp
			o.MinFeatureMove = tc.tf
			p := []divergence.Point{point(k, 2, 3, 3, 0), point(k, 4, 5, 5, dp)}
			f := []divergence.Point{point(k, 2, 3, 3, 0), point(k, 4, 5, 5, df)}
			r := mustMatch(t, p, f, o)
			mustCounts(t, r, 2, tc.events, 0)
			if tc.events == 1 {
				want := divergence.Bearish
				if k == pivots.Trough {
					want = divergence.Bullish
				}
				if r.Events[0].Kind != want {
					t.Fatal(r.Events)
				}
			}
		}
	}
}

// TestCancellation checks every observable cancellation boundary, including both cursor loops.
func TestCancellation(t *testing.T) {
	o := policy()
	o.MaxPoints = 2048
	o.MaxLag = 0
	p, f := make([]divergence.Point, 600), make([]divergence.Point, 600)
	for i := range p {
		p[i] = peak(int64(i), float64(i))
		f[i] = peak(int64(i), -float64(i))
	}
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	baseline := &stepContext{Context: parent, cancel: cancel}
	r, err := divergence.Match(baseline, p, f, o)
	if err != nil || r.IsNil() {
		t.Fatal(err)
	}
	// Four traversals of 600 rows require at least twelve periodic checks, plus stages.
	if baseline.calls < 17 {
		t.Fatalf("insufficient cancellation checks: %d", baseline.calls)
	}
	for n := 1; n <= baseline.calls; n++ {
		ctx, stop := context.WithCancel(context.Background())
		c := &stepContext{Context: ctx, cancel: stop, stop: n}
		mustFail(c, t, p, f, o, context.Canceled)
		stop()
	}
	// One price admits a long feature prefix; cancellation must not wait for the next price.
	p = []divergence.Point{peak(600, 1)}
	parent, stop := context.WithCancel(context.Background())
	defer stop()
	c := &stepContext{Context: parent, cancel: stop}
	_, err = divergence.Match(c, p, f, o)
	if err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= c.calls; n++ {
		ctx, stop := context.WithCancel(context.Background())
		mustFail(&stepContext{Context: ctx, cancel: stop, stop: n}, t, p, f, o, context.Canceled)
		stop()
	}
}

// TestEmptyAndWrappers anchors empty success, error identity and exact result projections.
func TestEmptyAndWrappers(t *testing.T) {
	ctx := context.Background()
	o := policy()
	for _, tc := range []struct {
		p, f []divergence.Point
		miss int
	}{{nil, nil, 0}, {[]divergence.Point{}, []divergence.Point{}, 0}, {[]divergence.Point{peak(2, 1)}, nil, 1}, {nil, []divergence.Point{peak(2, 1)}, 0}} {
		mustCounts(t, mustMatch(t, tc.p, tc.f, o), 0, 0, tc.miss)
	}
	p, f := golden()
	want := mustMatch(t, p, f, o)
	events, err := divergence.MatchEvents(ctx, p, f, o)
	if err != nil || len(events) != 1 || !sameEvent(events[0], want.Events[0]) {
		t.Fatal(events, err)
	}
	e, ok, err := divergence.MatchLatestEvent(ctx, p, f, o)
	if err != nil || !ok || !sameEvent(e, want.Events[0]) {
		t.Fatal(e, ok, err)
	}
	events, err = divergence.MatchEvents(ctx, nil, nil, o)
	if err != nil || events == nil || len(events) != 0 {
		t.Fatal(events, err)
	}
	e, ok, err = divergence.MatchLatestEvent(ctx, nil, nil, o)
	if err != nil || ok || e != (divergence.Event{}) {
		t.Fatal(e, ok, err)
	}
	events, err = divergence.MatchEvents(ctx, nil, nil, divergence.Options{})
	mustErrorIs(t, err, divergence.ErrOptions)
	if events != nil {
		t.Fatal(events)
	}
	e, ok, err = divergence.MatchLatestEvent(ctx, nil, nil, divergence.Options{})
	mustErrorIs(t, err, divergence.ErrOptions)
	if ok || e != (divergence.Event{}) {
		t.Fatal(e, ok)
	}
}

// FuzzPointAdmission exercises arbitrary coordinate, kind and binary64 inputs.
// The independently expressed domain predicate determines error class or empty-match success.
func FuzzPointAdmission(f *testing.F) {
	f.Add(uint8(pivots.Peak), int64(0), int64(1), int64(1), 0.0)
	f.Add(uint8(pivots.Trough), int64(math.MaxInt64-1), int64(math.MaxInt64), int64(math.MaxInt64), -math.MaxFloat64)
	f.Add(uint8(0), int64(-1), int64(-2), int64(-3), math.NaN())
	f.Fuzz(func(t *testing.T, kind uint8, i, k, a int64, v float64) {
		p := []divergence.Point{point(pivots.Kind(kind), i, k, a, v)}
		validKind := kind == uint8(pivots.Peak) || kind == uint8(pivots.Trough)
		validValue := v >= -math.MaxFloat64 && v <= math.MaxFloat64
		if !validKind || !validValue || !(i >= 0 && i < k && k <= a) {
			mustFail(context.Background(), t, p, nil, policy(), divergence.ErrEvent)
			return
		}
		mustCounts(t, mustMatch(t, p, nil, policy()), 0, 0, 1)
	})
}

// TestMaximumAxisSpan proves that even the largest admissible index distance
// uses subtraction without an overflowing addition or timestamp conversion.
func TestMaximumAxisSpan(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	o.MaxSpan = math.MaxInt64
	p := []divergence.Point{peak(0, 1), peak(math.MaxInt64-1, 4)}
	f := []divergence.Point{peak(0, 9), peak(math.MaxInt64-1, 4)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 2, 1, 0)
	if r.Events[0].KnownAt != math.MaxInt64 {
		t.Fatal(r.Events)
	}
}

// TestWrapperFailureIdentity checks every public error class through both projections.
// No projection may hide a late invalid row, arithmetic failure or context error.
func TestWrapperFailureIdentity(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	defer stop()
	o := policy()
	limited := o
	limited.MaxPoints = 1
	p, f := golden()
	overflowPrice := []divergence.Point{peak(2, -math.MaxFloat64), peak(4, math.MaxFloat64)}
	overflowFeature := []divergence.Point{peak(2, 4), peak(4, 1)}
	for _, tc := range []struct {
		name           string
		ctx            context.Context
		price, feature []divergence.Point
		options        divergence.Options
		want           error
	}{
		{"nil context", nil, p, f, o, divergence.ErrNilContext},
		{"canceled", canceled, p, f, o, context.Canceled},
		{"deadline", expired, p, f, o, context.DeadlineExceeded},
		{"options", ctx, p, f, divergence.Options{}, divergence.ErrOptions},
		{"budget", ctx, p, f, limited, divergence.ErrBudget},
		{"point", ctx, p, append(append([]divergence.Point(nil), f...), divergence.Point{}), o, divergence.ErrEvent},
		{"order", ctx, []divergence.Point{p[1], p[0]}, f, o, divergence.ErrOrder},
		{"range", ctx, overflowPrice, overflowFeature, o, divergence.ErrRange},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mustFail(tc.ctx, t, tc.price, tc.feature, tc.options, tc.want)
			// Both projections must preserve the sentinel and publish no artifact.
			events, err := divergence.MatchEvents(tc.ctx, tc.price, tc.feature, tc.options)
			mustErrorIs(t, err, tc.want)
			if events != nil {
				t.Fatalf("events on error: %+v", events)
			}
			event, ok, err := divergence.MatchLatestEvent(tc.ctx, tc.price, tc.feature, tc.options)
			mustErrorIs(t, err, tc.want)
			if ok || event != (divergence.Event{}) {
				t.Fatalf("latest on error: %+v, %t", event, ok)
			}
		})
	}
}

// TestLatestEventProjection proves that a complete delivery group may contain
// multiple witnesses and that a later miss does not rewrite historical evidence.
func TestLatestEventProjection(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	// Two same-kind witnesses share delivery row 9; the final price has no match.
	p := []divergence.Point{peak(2, 100), point(pivots.Peak, 4, 5, 9, 103), point(pivots.Peak, 6, 7, 9, 106), peak(10, 107)}
	f := []divergence.Point{peak(2, 80), point(pivots.Peak, 4, 5, 9, 76), point(pivots.Peak, 6, 7, 9, 72)}
	result := mustMatch(t, p, f, o)
	mustCounts(t, result, 3, 2, 1)
	if result.Events[0].KnownAt != 9 || result.Events[1].KnownAt != 9 {
		t.Fatal("expected two witnesses at one delivery coordinate")
	}
	last, ok := result.LatestEvent()
	if !ok || !sameEvent(last, result.Events[1]) || last.Second.Price.Pivot.Index != 6 {
		t.Fatalf("latest=%+v ok=%t", last, ok)
	}
	fromFacade, ok, err := divergence.MatchLatestEvent(context.Background(), p, f, o)
	if err != nil || !ok || !sameEvent(fromFacade, last) {
		t.Fatalf("projection=%+v ok=%t err=%v", fromFacade, ok, err)
	}
	events, err := divergence.MatchEvents(context.Background(), p, f, o)
	if err != nil || len(events) != 2 || !sameEvent(events[0], result.Events[0]) || !sameEvent(events[1], last) {
		t.Fatalf("full delivery group=%+v err=%v", events, err)
	}
	// Mutating the value or a separately projected ledger cannot change the canonical result.
	last.Second.Price.Pivot.Value = -1
	events[1].Second.Price.Pivot.Value = -2
	again, ok := result.LatestEvent()
	if !ok || !sameEvent(again, fromFacade) {
		t.Fatal("latest projection aliases caller-owned copies")
	}
	for _, absent := range []*divergence.MatchResult{nil, {}, mustMatch(t, nil, nil, o)} {
		if event, ok := absent.LatestEvent(); ok || event != (divergence.Event{}) {
			t.Fatalf("absent latest=%+v ok=%t", event, ok)
		}
	}
}
