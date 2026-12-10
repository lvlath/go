// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test centralizes public-contract assertions and deterministic fixtures.
// Comparisons preserve event bits and state ownership without reflection.
package doubleturn_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

// goldenOptions returns the explicit short-window policy used by the causal law fixtures.
func goldenOptions() doubleturn.Options {
	return doubleturn.Options{Pivots: pivots.Options{Left: 1, Right: 1}, MinSeparation: 2, MaxSeparation: 8, MaxWait: 3, Tolerance: .02, MinDepth: .1}
}

// mustErrorIs verifies stable error identity, including joined dependency causes.
func mustErrorIs(t testing.TB, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v; want errors.Is(%v)", err, target)
	}
}

// mustNew constructs an independent configured detector or stops the owning test.
func mustNew(t testing.TB, o doubleturn.Options) *doubleturn.Stream {
	t.Helper()
	s, err := doubleturn.New(o)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// mustPush checks the absence record as well as error admission on each accepted bar.
func mustPush(t testing.TB, s *doubleturn.Stream, v float64, valid bool) (doubleturn.Event, bool) {
	t.Helper()
	e, ok, err := s.Push(v, valid)
	if err != nil {
		t.Fatal(err)
	}
	if !ok && e != (doubleturn.Event{}) {
		t.Fatalf("nonzero absent event: %+v", e)
	}
	return e, ok
}

// feed submits the exact original grid, retaining only confirmed events.
func feed(t testing.TB, s *doubleturn.Stream, x []float64, mask []bool) []doubleturn.Event {
	t.Helper()
	out := make([]doubleturn.Event, 0)
	for i, v := range x {
		if e, ok := mustPush(t, s, v, mask == nil || mask[i]); ok {
			out = append(out, e)
		}
	}
	return out
}

// mustDetect executes the slice facade and guards successful empty ownership semantics.
func mustDetect(t testing.TB, x []float64, mask []bool, o doubleturn.Options) []doubleturn.Event {
	t.Helper()
	out, err := doubleturn.Detect(context.Background(), x, mask, o)
	if err != nil || out == nil {
		t.Fatalf("ledger=%v err=%v", out, err)
	}
	return out
}

// samePivot compares original coordinates, kind and exact binary64 payload.
func samePivot(a, b pivots.Event) bool {
	return a.Kind == b.Kind && a.Index == b.Index && a.KnownAt == b.KnownAt && math.Float64bits(a.Value) == math.Float64bits(b.Value)
}

// sameCandidate compares every pivot without tolerances or interface reflection.
func sameCandidate(a, b doubleturn.Candidate) bool {
	return a.Kind == b.Kind && samePivot(a.A, b.A) && samePivot(a.B, b.B) && samePivot(a.C, b.C)
}

// sameEvent compares both decision coordinates and the exact breakout close.
func sameEvent(a, b doubleturn.Event) bool {
	return sameCandidate(a.Candidate, b.Candidate) && a.GeometryKnownAt == b.GeometryKnownAt && a.BreakAt == b.BreakAt && math.Float64bits(a.BreakClose) == math.Float64bits(b.BreakClose)
}

// mustEvents compares complete chronological ledgers, not just event counts.
func mustEvents(t testing.TB, got, want []doubleturn.Event) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("event count got=%d want=%d\ngot=%+v\nwant=%+v", len(got), len(want), got, want)
	}
	for i := range got {
		if !sameEvent(got[i], want[i]) {
			t.Fatalf("event %d got=%+v want=%+v", i, got[i], want[i])
		}
	}
}

// mustState compares all serializable fields, including signed-zero bits and slice nilability.
func mustState(t testing.TB, a, b doubleturn.State) {
	t.Helper()
	if a.Version != b.Version || a.Options != b.Options || a.PivotState.Version != b.PivotState.Version || a.PivotState.Options != b.PivotState.Options || a.PivotState.Next != b.PivotState.Next || a.PrevValid != b.PrevValid || math.Float64bits(a.PrevClose) != math.Float64bits(b.PrevClose) || len(a.Recent) != len(b.Recent) || len(a.PivotState.Tail) != len(b.PivotState.Tail) || (a.Recent == nil) != (b.Recent == nil) || (a.PivotState.Tail == nil) != (b.PivotState.Tail == nil) || (a.Active == nil) != (b.Active == nil) {
		t.Fatalf("state mismatch\n%+v\n%+v", a, b)
	}
	for i, v := range a.PivotState.Tail {
		if math.Float64bits(v) != math.Float64bits(b.PivotState.Tail[i]) {
			t.Fatalf("tail mismatch at %d", i)
		}
	}
	for i, p := range a.Recent {
		if !samePivot(p, b.Recent[i]) {
			t.Fatalf("recent mismatch at %d", i)
		}
	}
	if a.Active != nil && !sameCandidate(*a.Active, *b.Active) {
		t.Fatalf("active mismatch: %+v vs %+v", a.Active, b.Active)
	}
}

// countedContext cancels a real context at a deterministic Err polling boundary.
// This avoids wall-clock races and preserves the Context Done/Err relationship.
type countedContext struct {
	context.Context
	calls, stop int
	cancel      context.CancelFunc
}

// newCountedContext creates an owned cancellation source with test-managed cleanup.
func newCountedContext(t testing.TB, stop int) *countedContext {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return &countedContext{Context: ctx, stop: stop, cancel: cancel}
}

// Err advances the logical cancellation schedule and delegates the actual context error.
func (c *countedContext) Err() error {
	c.calls++
	if c.stop > 0 && c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

// repeatedMarket produces deterministic separated top and bottom regimes for tests and benchmarks.
// Gaps isolate each cycle so its candidate cannot leak into the next instrument segment.
func repeatedMarket(n int) ([]float64, []bool) {
	cycle := []float64{8, 10, 7, 9.9, 8, 6, 0, 12, 10, 13, 10.1, 12, 14, 0}
	x := make([]float64, n)
	mask := make([]bool, n)
	for i := range x {
		x[i] = cycle[i%len(cycle)]
		mask[i] = x[i] > 0
	}
	return x, mask
}

// oraclePivots scans complete windows in physical order and rejects every tie or gap.
// Time O(nW); deliberately independent of the production monotone queues.
func oraclePivots(x []float64, mask []bool, o pivots.Options) []pivots.Event {
	out := make([]pivots.Event, 0)
	for i := o.Left; i < len(x)-o.Right; i++ {
		peak, trough := true, true
		for k := i - o.Left; k <= i+o.Right; k++ {
			if mask != nil && !mask[k] {
				peak, trough = false, false
				break
			}
			if k == i {
				continue
			}
			peak = peak && x[i] > x[k]
			trough = trough && x[i] < x[k]
		}
		kind := pivots.Kind(0)
		if peak {
			kind = pivots.Peak
		} else if trough {
			kind = pivots.Trough
		}
		if kind != 0 {
			out = append(out, pivots.Event{Kind: kind, Index: int64(i), KnownAt: int64(i + o.Right), Value: x[i]})
		}
	}
	return out
}

// rat converts a finite binary64 to its exact rational value, not its decimal spelling.
func rat(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }

// oracleGeometry evaluates the original ratio laws over exact rationals.
// Using division and 1-depth here intentionally differs from the production cross products.
func oracleGeometry(a, b, c pivots.Event, o doubleturn.Options) doubleturn.Kind {
	if c.Index-a.Index < o.MinSeparation || c.Index-a.Index > o.MaxSeparation {
		return 0
	}
	hi, lo := rat(max(a.Value, c.Value)), rat(min(a.Value, c.Value))
	symmetry := new(big.Rat).Quo(new(big.Rat).Sub(hi, lo), hi)
	if symmetry.Cmp(rat(o.Tolerance)) > 0 {
		return 0
	}
	one := big.NewRat(1, 1)
	if a.Kind == pivots.Peak && b.Kind == pivots.Trough && c.Kind == pivots.Peak {
		depth := new(big.Rat).Sub(one, new(big.Rat).Quo(rat(b.Value), lo))
		if depth.Cmp(rat(o.MinDepth)) >= 0 {
			return doubleturn.Top
		}
	}
	if a.Kind == pivots.Trough && b.Kind == pivots.Peak && c.Kind == pivots.Trough {
		depth := new(big.Rat).Sub(one, new(big.Rat).Quo(hi, rat(b.Value)))
		if depth.Cmp(rat(o.MinDepth)) >= 0 {
			return doubleturn.Bottom
		}
	}
	return 0
}

// oracleLedger reconstructs the latest qualifying triple from all already-known pivots at each bar.
// It does not keep an active candidate or FIFO across bars. A consumed identity is remembered
// solely to prohibit re-emission. A newer qualifying triple shadows every older one permanently.
func oracleLedger(x []float64, mask []bool, o doubleturn.Options) []doubleturn.Event {
	ps := oraclePivots(x, mask, o.Pivots)
	out := make([]doubleturn.Event, 0)
	consumed := make(map[int64]bool)
	segment := 0
	for j := 1; j < len(x); j++ {
		if mask != nil && !mask[j] {
			segment = j + 1
			continue
		}
		if mask != nil && !mask[j-1] {
			segment = j
			continue
		}
		for k := len(ps) - 1; k >= 2; k-- {
			a, b, c := ps[k-2], ps[k-1], ps[k]
			if c.KnownAt >= int64(j) {
				continue
			}
			if a.Index < int64(segment) {
				break
			}
			kind := oracleGeometry(a, b, c, o)
			if kind == 0 {
				continue
			}
			if consumed[c.KnownAt] || int64(j)-c.KnownAt > o.MaxWait {
				break
			}
			neck := b.Value
			if kind == doubleturn.Top && x[j-1] >= neck && x[j] < neck || kind == doubleturn.Bottom && x[j-1] <= neck && x[j] > neck {
				out = append(out, doubleturn.Event{Candidate: doubleturn.Candidate{Kind: kind, A: a, B: b, C: c}, GeometryKnownAt: c.KnownAt, BreakAt: int64(j), BreakClose: x[j]})
				consumed[c.KnownAt] = true
			}
			break
		}
	}
	return out
}

// benchmarkMarket generates a 100k-bar compatible oscillation regime for any admitted small shoulder.
// Every ramp spans four shoulders, so strict extrema confirm before the later neckline crossing.
func benchmarkMarket(n, shoulder int) ([]float64, []bool, doubleturn.Options) {
	span := 4*shoulder + 4
	anchors := []float64{100, 110, 90, 109, 80}
	cycle := make([]float64, 0, 4*span+2)
	for k := 0; k < len(anchors)-1; k++ {
		for j := 0; j < span; j++ {
			cycle = append(cycle, anchors[k]+(anchors[k+1]-anchors[k])*float64(j)/float64(span))
		}
	}
	cycle = append(cycle, anchors[len(anchors)-1], 0)
	x := make([]float64, n)
	valid := make([]bool, n)
	for i := range x {
		x[i] = cycle[i%len(cycle)]
		valid[i] = x[i] > 0
	}
	// End the block with a real masked coordinate, making repeated stream blocks independent.
	if n > 0 {
		x[n-1], valid[n-1] = 0, false
	}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: shoulder, Right: shoulder}, MinSeparation: 2, MaxSeparation: int64(2 * span), MaxWait: int64(span), Tolerance: .02, MinDepth: .1}
	return x, valid, opts
}

// rationalThreshold returns the nearest binary64 representation of an exact relative gap.
// It is used to choose neighboring policy values, not to classify production results.
func rationalThreshold(hi, lo float64) float64 {
	h, l := rat(hi), rat(lo)
	q := new(big.Rat).Quo(new(big.Rat).Sub(h, l), h)
	v, _ := q.Float64()
	return v
}
