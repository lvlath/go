// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test anchors causal timing, exact geometry and public admission laws.
// AI-Hints: expected events are checked by their actual decision index, never a pivot index.
package doubleturn_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

// TestDoubleTurn_TopGolden fixes all coordinates and values of the canonical top.
func TestDoubleTurn_TopGolden(t *testing.T) {
	x := []float64{8, 10, 7, 9.9, 8, 6}
	o := goldenOptions()
	want := doubleturn.Event{Candidate: doubleturn.Candidate{Kind: doubleturn.Top, A: pivots.Event{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: 10}, B: pivots.Event{Kind: pivots.Trough, Index: 2, KnownAt: 3, Value: 7}, C: pivots.Event{Kind: pivots.Peak, Index: 3, KnownAt: 4, Value: 9.9}}, GeometryKnownAt: 4, BreakAt: 5, BreakClose: 6}
	mustEvents(t, mustDetect(t, x, nil, o), []doubleturn.Event{want})
	for k := 0; k < len(x); k++ {
		mustEvents(t, mustDetect(t, x[:k], nil, o), nil)
	}
}

// TestDoubleTurn_BottomGolden fixes the mirrored positive-domain geometry.
func TestDoubleTurn_BottomGolden(t *testing.T) {
	x := []float64{12, 10, 13, 10.1, 12, 14}
	o := goldenOptions()
	want := doubleturn.Event{Candidate: doubleturn.Candidate{Kind: doubleturn.Bottom, A: pivots.Event{Kind: pivots.Trough, Index: 1, KnownAt: 2, Value: 10}, B: pivots.Event{Kind: pivots.Peak, Index: 2, KnownAt: 3, Value: 13}, C: pivots.Event{Kind: pivots.Trough, Index: 3, KnownAt: 4, Value: 10.1}}, GeometryKnownAt: 4, BreakAt: 5, BreakClose: 14}
	mustEvents(t, mustDetect(t, x, nil, o), []doubleturn.Event{want})
	for k := 0; k < len(x); k++ {
		mustEvents(t, mustDetect(t, x[:k], nil, o), nil)
	}
}

// TestDoubleTurn_TouchWithoutBreak checks both directional equality gates and the inclusive horizon.
func TestDoubleTurn_TouchWithoutBreak(t *testing.T) {
	for _, x := range [][]float64{{8, 10, 7, 9.9, 8, 7, 6}, {12, 10, 13, 10.1, 12, 13, 14}} {
		o := goldenOptions()
		o.MaxWait = 2
		s := mustNew(t, o)
		mustEvents(t, feed(t, s, x[:6], nil), nil)
		got := feed(t, s, x[6:], nil)
		if len(got) != 1 || got[0].BreakAt != 6 {
			t.Fatalf("touch/cross ledger=%+v", got)
		}
		mustEvents(t, got, oracleLedger(x, nil, o))
	}
}

// TestDoubleTurn_ExpiredMaxWait anchors age=MaxWait as live and age=MaxWait+1 as expired.
func TestDoubleTurn_ExpiredMaxWait(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 1
	s := mustNew(t, o)
	mustEvents(t, feed(t, s, []float64{8, 10, 7, 9.9, 8, 7}, nil), nil)
	if s.Snapshot().Active == nil {
		t.Fatal("expired too early")
	}
	mustEvents(t, feed(t, s, []float64{6}, nil), nil)
	if s.Snapshot().Active != nil {
		t.Fatal("candidate survived expiry")
	}
}

// TestDoubleTurn_PreConfirmationCrossingIgnored exercises a crossing on C.KnownAt and a later recross.
func TestDoubleTurn_PreConfirmationCrossingIgnored(t *testing.T) {
	o := goldenOptions()
	o.Pivots.Right = 2
	o.MaxWait = 4
	x := []float64{8, 9, 12, 9, 7, 9, 12, 9, 6, 5, 7, 8, 6}
	s := mustNew(t, o)
	mustEvents(t, feed(t, s, x[:9], nil), nil)
	state := s.Snapshot()
	if state.Active == nil || state.Active.C.KnownAt != 8 {
		t.Fatalf("geometry not registered: %+v", state)
	}
	mustEvents(t, feed(t, s, x[9:12], nil), nil)
	got := feed(t, s, x[12:], nil)
	if len(got) != 1 || got[0].BreakAt != 12 || got[0].GeometryKnownAt != 8 {
		t.Fatalf("recross=%+v", got)
	}
	mustEvents(t, got, oracleLedger(x, nil, o))
}

// TestDoubleTurn_SingleShotCandidate rules out repeated publication of a consumed triple.
func TestDoubleTurn_SingleShotCandidate(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 20
	x := []float64{8, 10, 7, 9.9, 8, 6, 8, 6, 8, 6}
	got := mustDetect(t, x, nil, o)
	if len(got) != 1 || got[0].BreakAt != 5 {
		t.Fatalf("repeated old candidate: %+v", got)
	}
	mustEvents(t, got, oracleLedger(x, nil, o))
}

// TestDoubleTurn_GapReset checks that a masked NaN consumes its original coordinate.
func TestDoubleTurn_GapReset(t *testing.T) {
	o := goldenOptions()
	x := []float64{8, 10, 7, 9.9, 8, math.NaN(), 6, 8, 10, 7, 9.9, 8, 6}
	mask := make([]bool, len(x))
	for i := range mask {
		mask[i] = i != 5
	}
	s := mustNew(t, o)
	mustEvents(t, feed(t, s, x[:6], mask[:6]), nil)
	st := s.Snapshot()
	if st.Active != nil || len(st.Recent) != 0 || st.PrevValid || math.Float64bits(st.PrevClose) != 0 || st.PivotState.Next != 6 || len(st.PivotState.Tail) != 0 {
		t.Fatalf("gap state=%+v", st)
	}
	got := feed(t, s, x[6:], mask[6:])
	if len(got) != 1 || got[0].BreakAt != 12 {
		t.Fatalf("post-gap ledger=%+v", got)
	}
	mustEvents(t, got, oracleLedger(x, mask, o))
}

// TestDoubleTurn_StrictFIFO forbids skipping an inconvenient repeated peak between qualifying endpoints.
func TestDoubleTurn_StrictFIFO(t *testing.T) {
	x := []float64{8, 10, 7, 9, 8, 8, 9.9, 8, 6}
	o := goldenOptions()
	s := mustNew(t, o)
	mustEvents(t, feed(t, s, x, nil), nil)
	st := s.Snapshot()
	if len(st.Recent) != 3 || st.Recent[0].Index != 2 || st.Recent[1].Index != 3 || st.Recent[2].Index != 6 {
		t.Fatalf("FIFO=%+v", st.Recent)
	}
}

// TestDoubleTurn_ReplacementAndSameBarPublication distinguishes replacement from old-candidate emission.
func TestDoubleTurn_ReplacementAndSameBarPublication(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 8
	for _, tc := range []struct {
		name       string
		x          []float64
		firstBreak int64
		count      int
	}{{"replace_without_break", []float64{8, 10, 7, 9.9, 8.5, 9.8, 9, 8}, 7, 1}, {"publish_then_replace", []float64{8, 10, 7, 9.9, 8.5, 9.8, 6, 9, 8}, 6, 2}} {
		t.Run(tc.name, func(t *testing.T) {
			s := mustNew(t, o)
			mustEvents(t, feed(t, s, tc.x[:6], nil), nil)
			if a := s.Snapshot().Active; a == nil || a.C.Index != 3 {
				t.Fatalf("invalid triple removed old: %+v", a)
			}
			e, ok := mustPush(t, s, tc.x[6], true)
			if ok != (tc.count == 2) || ok && e.Candidate.C.Index != 3 {
				t.Fatalf("old crossing=%+v %t", e, ok)
			}
			a := s.Snapshot().Active
			if a == nil || a.C.Index != 5 {
				t.Fatalf("replacement=%+v", a)
			}
			got := mustDetect(t, tc.x, nil, o)
			if len(got) != tc.count || got[0].BreakAt != tc.firstBreak || got[len(got)-1].Candidate.C.Index != 5 {
				t.Fatalf("ledger=%+v", got)
			}
			mustEvents(t, got, oracleLedger(tc.x, nil, o))
		})
	}
}

// TestDoubleTurn_ExactThresholds anchors inclusive dyadic thresholds for both geometries.
func TestDoubleTurn_ExactThresholds(t *testing.T) {
	for _, x := range [][]float64{{6, 8, 3, 6, 4, 2}, {9, 6, 16, 8, 12, 17}} {
		o := goldenOptions()
		o.Tolerance = .25
		o.MinDepth = .5
		for _, tol := range []float64{math.Nextafter(o.Tolerance, 0), o.Tolerance, math.Nextafter(o.Tolerance, 1)} {
			for _, depth := range []float64{math.Nextafter(o.MinDepth, 0), o.MinDepth, math.Nextafter(o.MinDepth, 1)} {
				p := o
				p.Tolerance = tol
				p.MinDepth = depth
				got := mustDetect(t, x, nil, p)
				mustEvents(t, got, oracleLedger(x, nil, p))
				expected := 0
				if tol >= .25 && depth <= .5 {
					expected = 1
				}
				if len(got) != expected {
					t.Fatalf("threshold equality: tol=%g depth=%g ledger=%+v", tol, depth, got)
				}
			}
		}
	}
}

// TestDoubleTurn_ExactBinary64Extremes drives both the FMA-certified path and exact integer fallback.
func TestDoubleTurn_ExactBinary64Extremes(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	maxPrice := math.MaxFloat64
	cases := [][]float64{{2 * tiny, 4 * tiny, tiny, 3 * tiny, 2 * tiny, tiny}, {2 * tiny, 4 * tiny, 2 * tiny, 4 * tiny, 3 * tiny, tiny}, {maxPrice / 2, maxPrice, tiny, maxPrice, maxPrice / 2, tiny}, {maxPrice / 2, maxPrice, maxPrice / 4, maxPrice, maxPrice / 2, maxPrice / 8}, {1, 2, .5, math.Nextafter(2, 0), 1, .25}, {2, 1, 4, 1, 2, 8}}
	for _, x := range cases {
		for _, tol := range []float64{0, tiny, .25, .5, math.Nextafter(1, 0)} {
			for _, depth := range []float64{tiny, .25, .5, math.Nextafter(1, 0)} {
				o := goldenOptions()
				o.Tolerance = tol
				o.MinDepth = depth
				mustEvents(t, mustDetect(t, x, nil, o), oracleLedger(x, nil, o))
			}
		}
	}
}

// TestDoubleTurn_FutureSuffixAndScaling checks prefix invariance and exact power-of-two scaling.
func TestDoubleTurn_FutureSuffixAndScaling(t *testing.T) {
	x, mask := repeatedMarket(70)
	o := goldenOptions()
	baseline := mustDetect(t, x, mask, o)
	for cut := 0; cut <= len(x); cut++ {
		changed := append([]float64(nil), x...)
		for j := cut; j < len(x); j++ {
			changed[j] = float64(j+1) * 100
		}
		got := mustDetect(t, changed, mask, o)
		n := 0
		for n < len(baseline) && baseline[n].BreakAt < int64(cut) {
			n++
		}
		m := 0
		for m < len(got) && got[m].BreakAt < int64(cut) {
			m++
		}
		mustEvents(t, got[:m], baseline[:n])
		mustEvents(t, mustDetect(t, x[:cut], mask[:cut], o), baseline[:n])
	}
	scaled := append([]float64(nil), x...)
	for i := range scaled {
		scaled[i] *= 8
	}
	got := mustDetect(t, scaled, mask, o)
	want := append([]doubleturn.Event(nil), baseline...)
	for i := range want {
		want[i].Candidate.A.Value *= 8
		want[i].Candidate.B.Value *= 8
		want[i].Candidate.C.Value *= 8
		want[i].BreakClose *= 8
	}
	mustEvents(t, got, want)
}

// TestDoubleTurn_AdmissionPrecedence covers whole-history validation before output and all option classes.
func TestDoubleTurn_AdmissionPrecedence(t *testing.T) {
	ctx := context.Background()
	o := goldenOptions()
	bad := o
	bad.MaxWait = 0
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		ctx  context.Context
		o    doubleturn.Options
		x    []float64
		mask []bool
		want error
	}{{nil, bad, []float64{math.NaN()}, []bool{}, doubleturn.ErrInput}, {canceled, bad, nil, []bool{true}, context.Canceled}, {ctx, bad, []float64{math.NaN()}, []bool{}, doubleturn.ErrOption}, {ctx, o, []float64{math.NaN()}, []bool{}, doubleturn.ErrShape}, {ctx, o, []float64{0, math.Inf(1)}, nil, doubleturn.ErrNonFinite}, {ctx, o, []float64{math.Inf(-1)}, nil, doubleturn.ErrNonFinite}, {ctx, o, []float64{math.NaN()}, nil, doubleturn.ErrNonFinite}, {ctx, o, []float64{math.Copysign(0, -1)}, nil, doubleturn.ErrPrice}, {ctx, o, []float64{-1}, nil, doubleturn.ErrPrice}} {
		r, err := doubleturn.DetectResult(tc.ctx, tc.x, tc.mask, tc.o)
		mustErrorIs(t, err, tc.want)
		if r != nil {
			t.Fatal("partial result")
		}
		out, err := doubleturn.Detect(tc.ctx, tc.x, tc.mask, tc.o)
		mustErrorIs(t, err, tc.want)
		if out != nil {
			t.Fatal("partial slice")
		}
	}
	for _, mutate := range []func(*doubleturn.Options){func(p *doubleturn.Options) { p.MinSeparation = 1 }, func(p *doubleturn.Options) { p.MaxSeparation = 1 }, func(p *doubleturn.Options) { p.MaxWait = 0 }, func(p *doubleturn.Options) { p.Tolerance = -1 }, func(p *doubleturn.Options) { p.Tolerance = 1 }, func(p *doubleturn.Options) { p.Tolerance = math.NaN() }, func(p *doubleturn.Options) { p.MinDepth = 0 }, func(p *doubleturn.Options) { p.MinDepth = 1 }, func(p *doubleturn.Options) { p.MinDepth = math.Inf(1) }} {
		p := o
		mutate(&p)
		s, err := doubleturn.New(p)
		mustErrorIs(t, err, doubleturn.ErrOption)
		if s != nil {
			t.Fatal("invalid stream published")
		}
	}
	for _, piv := range []pivots.Options{{Left: 0, Right: 1}, {Left: 1, Right: 0}, {Left: math.MaxInt, Right: 1}} {
		p := o
		p.Pivots = piv
		_, err := doubleturn.New(p)
		mustErrorIs(t, err, doubleturn.ErrOption)
		mustErrorIs(t, err, pivots.ErrOption)
	}
	mustErrorIs(t, doubleturn.ErrNilContext, doubleturn.ErrInput)
}

// TestDoubleTurn_EmptyAndOversizedWarmup checks nil versus non-nil empty masks and eager-allocation avoidance.
func TestDoubleTurn_EmptyAndOversizedWarmup(t *testing.T) {
	o := goldenOptions()
	for _, mask := range [][]bool{nil, {}} {
		r, err := doubleturn.DetectResult(context.Background(), nil, mask, o)
		if err != nil || r.IsNil() || r.Events == nil || len(r.Events) != 0 {
			t.Fatalf("empty result=%+v err=%v", r, err)
		}
	}
	mustEvents(t, mustDetect(t, []float64{math.NaN(), math.Inf(1), 0}, []bool{false, false, false}, o), nil)
	o.Pivots.Left = math.MaxInt - 2
	mustEvents(t, mustDetect(t, []float64{1, 2, 3}, nil, o), nil)
	_, err := doubleturn.Detect(context.Background(), []float64{1, 0}, nil, o)
	mustErrorIs(t, err, doubleturn.ErrPrice)
}

// TestDoubleTurn_CancellationAtEveryGate exhausts the deterministic polling points of every facade.
func TestDoubleTurn_CancellationAtEveryGate(t *testing.T) {
	x, mask := repeatedMarket(4096)
	o := goldenOptions()
	for _, run := range []func(context.Context, []float64, []bool, doubleturn.Options) ([]doubleturn.Event, error){doubleturn.Detect, doubleturn.DetectTops, doubleturn.DetectBottoms} {
		probe := newCountedContext(t, 0)
		got, err := run(probe, x, mask, o)
		if err != nil || len(got) == 0 {
			t.Fatalf("probe err=%v len=%d", err, len(got))
		}
		for stop := 1; stop <= probe.calls; stop++ {
			c := newCountedContext(t, stop)
			got, err := run(c, x, mask, o)
			mustErrorIs(t, err, context.Canceled)
			if got != nil {
				t.Fatalf("partial output at poll %d", stop)
			}
		}
	}
}

// TestDoubleTurn_KindProjections checks both-kind competition, detached subsets and all/none cases.
func TestDoubleTurn_KindProjections(t *testing.T) {
	ctx := context.Background()
	o := goldenOptions()
	x, mask := repeatedMarket(28)
	all := mustDetect(t, x, mask, o)
	for _, tc := range []struct {
		kind doubleturn.Kind
		run  func(context.Context, []float64, []bool, doubleturn.Options) ([]doubleturn.Event, error)
	}{{doubleturn.Top, doubleturn.DetectTops}, {doubleturn.Bottom, doubleturn.DetectBottoms}} {
		want := make([]doubleturn.Event, 0)
		for _, e := range all {
			if e.Candidate.Kind == tc.kind {
				want = append(want, e)
			}
		}
		got, err := tc.run(ctx, x, mask, o)
		if err != nil {
			t.Fatal(err)
		}
		mustEvents(t, got, want)
		if cap(got) != len(got) {
			t.Fatal("subset retained discarded storage")
		}
		got[0].BreakClose = 123
		mustEvents(t, mustDetect(t, x, mask, o), all)
		for _, data := range [][]float64{{8, 10, 7, 9.9, 8, 6}, {12, 10, 13, 10.1, 12, 14}, nil} {
			got, err := tc.run(ctx, data, nil, o)
			if err != nil || got == nil {
				t.Fatalf("projection=%v err=%v", got, err)
			}
			for _, e := range got {
				if e.Candidate.Kind != tc.kind {
					t.Fatal("wrong kind")
				}
			}
		}
		got, err = tc.run(ctx, []float64{0}, nil, o)
		mustErrorIs(t, err, doubleturn.ErrPrice)
		if got != nil {
			t.Fatal("partial projection")
		}
	}
}

// TestResult_IsNilInterface verifies pointer identity through the structural Nilable contract.
func TestResult_IsNilInterface(t *testing.T) {
	var r *doubleturn.Result
	var v core.Nilable = r
	if !v.IsNil() {
		t.Fatal("typed nil not detected")
	}
	v = &doubleturn.Result{}
	if v.IsNil() {
		t.Fatal("non-nil empty result misclassified")
	}
}

// TestDoubleTurn_ImpossibleSeparation verifies the exact horizon bound, not an arbitrary length cutoff.
func TestDoubleTurn_ImpossibleSeparation(t *testing.T) {
	o := goldenOptions()
	x := []float64{8, 10, 7, 9.9, 8, 6}
	o.MinSeparation = 3
	mustEvents(t, mustDetect(t, x, nil, o), nil)
	bad := append([]float64(nil), x...)
	bad[len(bad)-1] = math.NaN()
	_, err := doubleturn.Detect(context.Background(), bad, nil, o)
	mustErrorIs(t, err, doubleturn.ErrNonFinite)
	o.MinSeparation = 2
	got := mustDetect(t, x, nil, o)
	if len(got) != 1 {
		t.Fatal("inclusive maximum separation was skipped")
	}
}

// TestDoubleTurn_WarmupCancellation protects the empty-success path from canceled publication.
func TestDoubleTurn_WarmupCancellation(t *testing.T) {
	o := goldenOptions()
	x := []float64{1, 2}
	c := newCountedContext(t, 0)
	must, err := doubleturn.Detect(c, x, nil, o)
	if err != nil || must == nil {
		t.Fatalf("probe: %v", err)
	}
	for stop := 1; stop <= c.calls; stop++ {
		out, err := doubleturn.Detect(newCountedContext(t, stop), x, nil, o)
		mustErrorIs(t, err, context.Canceled)
		if out != nil {
			t.Fatal("canceled warmup published a slice")
		}
	}
}

// TestDoubleTurn_CrossingBeforeConfirmation verifies that a prior cross and a behind-neck close do not publish.
func TestDoubleTurn_CrossingBeforeConfirmation(t *testing.T) {
	o := goldenOptions()
	o.Pivots.Right = 3
	o.MaxWait = 4
	x := []float64{8, 9, 12, 9, 7, 9, 12, 9, 6, 5, 7, 8, 6}
	s := mustNew(t, o)
	mustEvents(t, feed(t, s, x[:10], nil), nil)
	a := s.Snapshot().Active
	if a == nil || a.C.KnownAt != 9 {
		t.Fatalf("expected delayed geometry: %+v", a)
	}
	mustEvents(t, feed(t, s, x[10:12], nil), nil)
	got := feed(t, s, x[12:], nil)
	if len(got) != 1 || got[0].BreakAt != 12 {
		t.Fatalf("recross=%+v", got)
	}
	mustEvents(t, got, oracleLedger(x, nil, o))
}

// Compile-time check against the library's actual shared interface, including a typed nil receiver.
var _ core.Nilable = (*doubleturn.Result)(nil)
