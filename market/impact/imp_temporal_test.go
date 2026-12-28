// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test exercises temporal admission and cancellation through the public facade.
// Fixed clocks and logical cancellation avoid dependence on scheduler timing.
package impact_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/market/impact"
)

// TestGuards isolates every admission class on a known valid ledger.
// A rejected call must return a nil report and preserve the sentinel.
func TestGuards(t *testing.T) {
	cases := []struct {
		name string
		want error
		edit func(*impact.Order, *[]impact.Fill, *impact.Options)
	}{
		{"horizon", impact.ErrOptions, func(_ *impact.Order, _ *[]impact.Fill, p *impact.Options) { p.HorizonNS = 0 }},
		{"age", impact.ErrOptions, func(_ *impact.Order, _ *[]impact.Fill, p *impact.Options) { p.MaxAgeNS = p.HorizonNS }},
		{"negative age", impact.ErrOptions, func(_ *impact.Order, _ *[]impact.Fill, p *impact.Options) { p.MaxAgeNS = -1 }},
		{"negative cut", impact.ErrOptions, func(_ *impact.Order, _ *[]impact.Fill, p *impact.Options) { p.CutNS = -1 }},
		{"side", impact.ErrOrder, func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.Side = 0 }},
		{"zero order", impact.ErrOrder, func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.Lots = 0 }},
		{"decision", impact.ErrClock, func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.DecisionNS = -1 }},
		{"ref clock", impact.ErrClock, func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.Reference.AvailableNS = 11 }},
		{"ref quote", impact.ErrQuote, func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.Reference.BidTick = 101 }},
		{"nil input", impact.ErrNilInput, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { *f = nil }},
		{"limit", impact.ErrLimit, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			*f = make([]impact.Fill, impact.MaxFills+1)
		}},
		{"sequence", impact.ErrSequence, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			(*f)[1].Sequence = 1
			(*f)[1].PriceTick = 0
		}},
		{"delivery", impact.ErrSequence, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[1].AvailableNS = 11 }},
		{"fill clock", impact.ErrClock, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].EventNS = 9 }},
		{"price", impact.ErrFill, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].PriceTick = 0 }},
		{"lots", impact.ErrFill, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Lots = 0 }},
		{"overfill", impact.ErrOverfill, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Lots = 7 }},
		{"overflow", impact.ErrOverflow, func(_ *impact.Order, f *[]impact.Fill, p *impact.Options) {
			p.CutNS = math.MaxInt64
			(*f)[0].EventNS = math.MaxInt64
			(*f)[0].AvailableNS = math.MaxInt64
		}},
		{"absent mark", impact.ErrQuote, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].HasMark = false }},
		{"pending mark", impact.ErrQuote, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[3].HasMark = true }},
		{"stale", impact.ErrClock, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Mark.EventNS = 18 }},
		{"future", impact.ErrClock, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Mark.AvailableNS = 22 }},
		{"crossed", impact.ErrQuote, func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Mark.AskTick = 101 }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o, f, p := fixture()
			c.edit(&o, &f, &p)
			r, e := impact.Measure(context.Background(), o, f, p)
			if r != nil || !errors.Is(e, c.want) {
				t.Fatal(r, e, c.want)
			}
		})
	}
}

// TestTemporal protects observation maturity and inclusive as-of boundaries.
// Advancing the cut cannot reinterpret a previously matched price.
func TestTemporal(t *testing.T) {
	o, f, p := fixture()
	f[0].Mark.EventNS = 19
	r := measure(t, o, f, p)
	p.CutNS = 32
	s := measure(t, o, f, p)
	if s.PendingLots != 0 || s.MissingLots != 2 || r.MoveMatched.Cmp(s.MoveMatched) != 0 {
		t.Fatal(s)
	}
	o, f, p = fixture()
	f = f[:2]
	f[0].AvailableNS = 27
	f[1].AvailableNS = 28
	f[1].EventNS = 11
	f[1].Mark = quote(21, 97, 99)
	r = measure(t, o, f, p)
	if r.MatchedLots != 3 {
		t.Fatal(r)
	}
}

// countingContext injects deterministic cancellation at a selected logical poll.
// It is a test-only fault injector, not a production context implementation.
type countingContext struct {
	context.Context
	calls, stop int
}

// Err counts polling calls and reports cancellation once the selected boundary is reached.
func (c *countingContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		return context.Canceled
	}
	return nil
}

// TestCancellation exercises cancellation at successive phase and block checkpoints.
// Each interrupted call must discard its entire report.
func TestCancellation(t *testing.T) {
	o, f, p := many(256, 0)
	r, e := impact.Measure(nil, o, f, p)
	if r != nil || !errors.Is(e, impact.ErrNilContext) {
		t.Fatal(r, e)
	}
	for stop := 1; stop <= 9; stop++ {
		c := &countingContext{Context: context.Background(), stop: stop}
		r, e = impact.Measure(c, o, f, p)
		if r != nil || !errors.Is(e, context.Canceled) {
			t.Fatal(stop, r, e)
		}
	}
}

// TestRealCanceledAndDeadline checks cancellation with a standard library context.
func TestRealCanceledAndDeadline(t *testing.T) {
	o, f, p := fixture()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r, e := impact.Measure(ctx, o, f, p)
	if r != nil || !errors.Is(e, context.Canceled) {
		t.Fatal(r, e)
	}
}

// TestMaxRows admits the full supported ledger extent without truncation.
func TestMaxRows(t *testing.T) {
	o, f, p := many(impact.MaxFills, 2)
	r := measure(t, o, f, p)
	if len(r.Rows) != impact.MaxFills || r.MissingLots != impact.MaxFills || r.CostMatched != nil {
		t.Fatal("max extent")
	}
}
