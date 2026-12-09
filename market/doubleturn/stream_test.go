// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test verifies transactional ownership, snapshot admission and exact replay.
// AI-Hints: rejected input must preserve the next observation index as well as the candidate.
package doubleturn_test

import (
	"encoding/json"
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

// TestDoubleTurn_SnapshotRestoreParity replays every cut, including a serialized checkpoint.
func TestDoubleTurn_SnapshotRestoreParity(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 20
	x, mask := repeatedMarket(56)
	for _, tc := range []struct {
		x    []float64
		mask []bool
		o    doubleturn.Options
	}{{x, mask, o}, {[]float64{8, 10, 7, 9.9, 8.5, 9.8, 6, 9, 8, 10.2, 9, 9.1, 8, 11, 7.5, 12, 8}, nil, o}, {[]float64{8, 10, 7, 9.9, 8, 8.2, 8, 8.6, 8, 11, 8, 12, 8, 13, 8, 7}, nil, o}} {
		want := mustDetect(t, tc.x, tc.mask, tc.o)
		for cut := 0; cut <= len(tc.x); cut++ {
			s := mustNew(t, tc.o)
			var preMask, postMask []bool
			if tc.mask != nil {
				preMask, postMask = tc.mask[:cut], tc.mask[cut:]
			}
			prefix := feed(t, s, tc.x[:cut], preMask)
			state := s.Snapshot()
			encoded, err := json.Marshal(state)
			if err != nil {
				t.Fatal(err)
			}
			var decoded doubleturn.State
			if err = json.Unmarshal(encoded, &decoded); err != nil {
				t.Fatal(err)
			}
			r := mustNew(t, tc.o)
			if err = r.Restore(decoded); err != nil {
				t.Fatalf("cut=%d restore: %v state=%+v", cut, err, decoded)
			}
			mustState(t, r.Snapshot(), s.Snapshot())
			a := feed(t, s, tc.x[cut:], postMask)
			b := feed(t, r, tc.x[cut:], postMask)
			mustEvents(t, a, b)
			mustEvents(t, append(prefix, b...), want)
			mustState(t, r.Snapshot(), s.Snapshot())
		}
	}
}

// TestDoubleTurn_SnapshotRandomized exercises reachable states across asymmetric shoulders and gaps.
func TestDoubleTurn_SnapshotRandomized(t *testing.T) {
	rng := rand.New(rand.NewSource(4426))
	for trial := 0; trial < 160; trial++ {
		o := goldenOptions()
		o.Pivots.Left = 1 + rng.Intn(4)
		o.Pivots.Right = 1 + rng.Intn(4)
		o.Tolerance = .5
		o.MaxSeparation = 24
		o.MaxWait = 20
		s := mustNew(t, o)
		r := mustNew(t, o)
		for j := 0; j < 60; j++ {
			v := float64(1 + rng.Intn(12))
			valid := rng.Intn(17) != 0
			e, ok := mustPush(t, s, v, valid)
			f, ok2 := mustPush(t, r, v, valid)
			if ok != ok2 || !sameEvent(e, f) {
				t.Fatal("continuation divergence")
			}
			st := s.Snapshot()
			if err := r.Restore(st); err != nil {
				t.Fatalf("trial=%d j=%d err=%v state=%+v", trial, j, err, st)
			}
			mustState(t, s.Snapshot(), r.Snapshot())
		}
	}
}

// TestDoubleTurn_PushAtomicity proves rejected values preserve an active candidate and its crossing.
func TestDoubleTurn_PushAtomicity(t *testing.T) {
	o := goldenOptions()
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8}, nil)
	before := s.Snapshot()
	for _, tc := range []struct {
		v    float64
		want error
	}{{math.NaN(), doubleturn.ErrNonFinite}, {math.Inf(1), doubleturn.ErrNonFinite}, {math.Inf(-1), doubleturn.ErrNonFinite}, {0, doubleturn.ErrPrice}, {math.Copysign(0, -1), doubleturn.ErrPrice}, {-7, doubleturn.ErrPrice}} {
		e, ok, err := s.Push(tc.v, true)
		mustErrorIs(t, err, tc.want)
		if ok || e != (doubleturn.Event{}) {
			t.Fatal("error published an event")
		}
		mustState(t, s.Snapshot(), before)
	}
	got := feed(t, s, []float64{6}, nil)
	if len(got) != 1 || got[0].BreakAt != 5 {
		t.Fatalf("rejected input changed decision: %+v", got)
	}
}

// TestDoubleTurn_NilAndExhaustedStreams checks receiver and counter admission before price inspection.
func TestDoubleTurn_NilAndExhaustedStreams(t *testing.T) {
	var zero doubleturn.Stream
	for _, s := range []*doubleturn.Stream{nil, &zero} {
		e, ok, err := s.Push(math.NaN(), true)
		mustErrorIs(t, err, doubleturn.ErrState)
		if ok || e != (doubleturn.Event{}) {
			t.Fatal("unconfigured event")
		}
		mustState(t, s.Snapshot(), doubleturn.State{})
		mustErrorIs(t, s.Restore(doubleturn.State{}), doubleturn.ErrState)
	}
	s := mustNew(t, goldenOptions())
	st := s.Snapshot()
	st.PivotState.Next = math.MaxInt64 - 1
	if err := s.Restore(st); err != nil {
		t.Fatal(err)
	}
	mustPush(t, s, math.NaN(), false)
	before := s.Snapshot()
	if before.PivotState.Next != math.MaxInt64 {
		t.Fatal("last admitted index not consumed")
	}
	for _, valid := range []bool{true, false} {
		e, ok, err := s.Push(math.NaN(), valid)
		mustErrorIs(t, err, doubleturn.ErrRange)
		if ok || e != (doubleturn.Event{}) {
			t.Fatal("exhausted event")
		}
		mustState(t, s.Snapshot(), before)
	}
}

// TestDoubleTurn_SnapshotOwnership mutates both exported snapshots and restored source buffers.
func TestDoubleTurn_SnapshotOwnership(t *testing.T) {
	o := goldenOptions()
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8}, nil)
	want := s.Snapshot()
	r := mustNew(t, o)
	alias := s.Snapshot()
	if err := r.Restore(alias); err != nil {
		t.Fatal(err)
	}
	alias.Active.C.Value = 123
	alias.Recent[0].Value = 222
	alias.PivotState.Tail[0] = 333
	mustState(t, s.Snapshot(), want)
	mustState(t, r.Snapshot(), want)
	mustEvents(t, feed(t, s, []float64{6}, nil), feed(t, r, []float64{6}, nil))
}

// TestDoubleTurn_CorruptStateTable changes one structural or mathematical law at a time.
func TestDoubleTurn_CorruptStateTable(t *testing.T) {
	o := goldenOptions()
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8}, nil)
	before := s.Snapshot()
	for _, tc := range []struct {
		name   string
		change func(*doubleturn.State)
	}{
		{"outer version", func(st *doubleturn.State) { st.Version++ }},
		{"outer options", func(st *doubleturn.State) { st.Options.MaxWait++ }},
		{"nested version", func(st *doubleturn.State) { st.PivotState.Version++ }},
		{"nested options", func(st *doubleturn.State) { st.PivotState.Options.Left++ }},
		{"negative next", func(st *doubleturn.State) { st.PivotState.Next = -1 }},
		{"oversize tail", func(st *doubleturn.State) { st.PivotState.Tail = append(st.PivotState.Tail, 8) }},
		{"tail beyond next", func(st *doubleturn.State) { st.PivotState.Next = 1 }},
		{"oversize recent", func(st *doubleturn.State) { st.Recent = append(st.Recent, st.Recent[2]) }},
		{"false validity", func(st *doubleturn.State) { st.PrevValid = false }},
		{"missing tail", func(st *doubleturn.State) { st.PivotState.Tail = nil }},
		{"previous mismatch", func(st *doubleturn.State) { st.PrevClose++ }},
		{"nonpositive tail", func(st *doubleturn.State) { st.PivotState.Tail[0] = 0 }},
		{"nonfinite tail", func(st *doubleturn.State) { st.PivotState.Tail[0] = math.NaN() }},
		{"short warmup tail", func(st *doubleturn.State) { st.PivotState.Tail = st.PivotState.Tail[1:] }},
		{"wrong event kind", func(st *doubleturn.State) { st.Recent[0].Kind = 0 }},
		{"negative event", func(st *doubleturn.State) { st.Recent[0].Value = -1 }},
		{"infinite event", func(st *doubleturn.State) { st.Recent[0].Value = math.Inf(1) }},
		{"index before left", func(st *doubleturn.State) { st.Recent[0].Index = 0 }},
		{"wrong lag", func(st *doubleturn.State) { st.Recent[0].KnownAt++ }},
		{"known at next", func(st *doubleturn.State) { st.Recent[2].KnownAt = st.PivotState.Next }},
		{"wrong retained center", func(st *doubleturn.State) { st.Recent[2].Value++ }},
		{"non-strict window", func(st *doubleturn.State) {
			st.PivotState.Tail[1] = st.Recent[2].Value
			st.PrevClose = st.Recent[2].Value
		}},
		{"reordered FIFO", func(st *doubleturn.State) { st.Recent[0], st.Recent[1] = st.Recent[1], st.Recent[0] }},
		{"active bad own pivot", func(st *doubleturn.State) { st.Active.A.Value = 0 }},
		{"active wrong kind", func(st *doubleturn.State) { st.Active.Kind = doubleturn.Bottom }},
		{"active zero kind", func(st *doubleturn.State) { st.Active.Kind = 0 }},
		{"active conflict", func(st *doubleturn.State) { st.Active.A.Value = 10.01 }},
		{"active missing FIFO", func(st *doubleturn.State) { st.Recent = st.Recent[1:] }},
		{"active expired", func(st *doubleturn.State) { st.PivotState.Next += 10 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := s.Snapshot()
			tc.change(&bad)
			err := s.Restore(bad)
			mustErrorIs(t, err, doubleturn.ErrState)
			if tc.name == "nested version" {
				mustErrorIs(t, err, pivots.ErrState)
			}
			mustState(t, s.Snapshot(), before)
		})
	}
	// A rejected checkpoint must not suppress the very next crossing.
	got := feed(t, s, []float64{6}, nil)
	if len(got) != 1 || got[0].BreakAt != 5 {
		t.Fatal("restore changed continuation")
	}
}

// TestDoubleTurn_CorruptGapState protects canonical positive zero and empty queues at reset.
func TestDoubleTurn_CorruptGapState(t *testing.T) {
	s := mustNew(t, goldenOptions())
	mustPush(t, s, math.NaN(), false)
	before := s.Snapshot()
	for _, change := range []func(*doubleturn.State){func(st *doubleturn.State) { st.PrevClose = math.Copysign(0, -1) }, func(st *doubleturn.State) { st.PivotState.Tail = []float64{1} }, func(st *doubleturn.State) { st.Recent = []pivots.Event{{Kind: pivots.Peak}} }, func(st *doubleturn.State) { st.Active = &doubleturn.Candidate{} }} {
		bad := s.Snapshot()
		change(&bad)
		mustErrorIs(t, s.Restore(bad), doubleturn.ErrState)
		mustState(t, s.Snapshot(), before)
	}
}

// TestDoubleTurn_RejectSupersededCandidate anchors latest-qualifying replacement in snapshot admission.
func TestDoubleTurn_RejectSupersededCandidate(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 8
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8.5}, nil)
	old := s.Snapshot()
	feed(t, s, []float64{9.8, 9}, nil)
	before := s.Snapshot()
	bad := s.Snapshot()
	bad.Active = old.Active
	mustErrorIs(t, s.Restore(bad), doubleturn.ErrState)
	mustState(t, s.Snapshot(), before)
}

// TestDoubleTurn_RejectContradictoryHistoricalPivots tests a conflict outside the retained tail.
func TestDoubleTurn_RejectContradictoryHistoricalPivots(t *testing.T) {
	o := goldenOptions()
	s := mustNew(t, o)
	st := s.Snapshot()
	st.PivotState.Next = 30
	st.PivotState.Tail = []float64{20, 21}
	st.PrevValid = true
	st.PrevClose = 21
	st.Recent = []pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: 10}, {Kind: pivots.Peak, Index: 2, KnownAt: 3, Value: 9}}
	mustErrorIs(t, s.Restore(st), doubleturn.ErrState)
	st.Recent[1].Value = 11
	mustErrorIs(t, s.Restore(st), doubleturn.ErrState)
}

// TestDoubleTurn_MissingActiveIdentity rejects a FIFO that omits an active pivot within its retained range.
func TestDoubleTurn_MissingActiveIdentity(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = 20
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8}, nil)
	before := s.Snapshot()
	bad := s.Snapshot()
	bad.PivotState.Next = 15
	bad.PivotState.Tail = []float64{8, 8}
	bad.PrevClose = 8
	bad.Recent[2] = pivots.Event{Kind: pivots.Peak, Index: 4, KnownAt: 5, Value: 9.5}
	mustErrorIs(t, s.Restore(bad), doubleturn.ErrState)
	mustState(t, s.Snapshot(), before)
}

// TestDoubleTurn_MaxIndexCrossing verifies that elapsed-index checks remain safe near MaxInt64.
func TestDoubleTurn_MaxIndexCrossing(t *testing.T) {
	o := goldenOptions()
	o.MaxWait = math.MaxInt64
	o.MaxSeparation = math.MaxInt64
	s := mustNew(t, o)
	feed(t, s, []float64{8, 10, 7, 9.9, 8}, nil)
	st := s.Snapshot()
	delta := int64(math.MaxInt64) - 1 - st.PivotState.Next
	st.PivotState.Next += delta
	for i := range st.Recent {
		st.Recent[i].Index += delta
		st.Recent[i].KnownAt += delta
	}
	st.Active.A, st.Active.B, st.Active.C = st.Recent[0], st.Recent[1], st.Recent[2]
	if err := s.Restore(st); err != nil {
		t.Fatal(err)
	}
	e, ok := mustPush(t, s, 6, true)
	if !ok || e.BreakAt != math.MaxInt64-1 || e.GeometryKnownAt != math.MaxInt64-2 {
		t.Fatalf("near-limit crossing: %+v", e)
	}
	before := s.Snapshot()
	_, _, err := s.Push(7, true)
	mustErrorIs(t, err, doubleturn.ErrRange)
	mustState(t, s.Snapshot(), before)
}

// TestDoubleTurn_CrossSequenceWindowEvidence rejects disjoint identities whose strict windows conflict.
func TestDoubleTurn_CrossSequenceWindowEvidence(t *testing.T) {
	o := goldenOptions()
	o.Pivots.Left = 2
	o.MaxWait = 30
	s := mustNew(t, o)
	before := s.Snapshot()
	state := s.Snapshot()
	state.PivotState.Next = 30
	state.PivotState.Tail = []float64{8, 9, 10}
	state.PrevValid = true
	state.PrevClose = 10
	state.Active = &doubleturn.Candidate{Kind: doubleturn.Top, A: pivots.Event{Kind: pivots.Peak, Index: 2, KnownAt: 3, Value: 10}, B: pivots.Event{Kind: pivots.Trough, Index: 4, KnownAt: 5, Value: 7}, C: pivots.Event{Kind: pivots.Peak, Index: 6, KnownAt: 7, Value: 10}}
	// The active C's right shoulder includes the later first peak, contradicting C's value.
	state.Recent = []pivots.Event{{Kind: pivots.Peak, Index: 7, KnownAt: 8, Value: 11}, {Kind: pivots.Trough, Index: 9, KnownAt: 10, Value: 9}, {Kind: pivots.Peak, Index: 11, KnownAt: 12, Value: 12}}
	mustErrorIs(t, s.Restore(state), doubleturn.ErrState)
	mustState(t, s.Snapshot(), before)
}

// TestDoubleTurn_IndependentConcurrentStreams exercises the supported ownership model under race detection.
func TestDoubleTurn_IndependentConcurrentStreams(t *testing.T) {
	x, mask := repeatedMarket(700)
	o := goldenOptions()
	want := mustDetect(t, x, mask, o)
	const workers = 4
	type outcome struct {
		events []doubleturn.Event
		err    error
	}
	done := make(chan outcome, workers)
	for i := 0; i < workers; i++ {
		go func() {
			s, err := doubleturn.New(o)
			if err != nil {
				done <- outcome{err: err}
				return
			}
			events := make([]doubleturn.Event, 0, len(want))
			for j, v := range x {
				e, ok, err := s.Push(v, mask[j])
				if err != nil {
					done <- outcome{err: err}
					return
				}
				if ok {
					events = append(events, e)
				}
			}
			done <- outcome{events: events}
		}()
	}
	// Collect on the owning test goroutine; never call Fatal from a worker.
	for i := 0; i < workers; i++ {
		r := <-done
		if r.err != nil {
			t.Fatal(r.err)
		}
		mustEvents(t, r.events, want)
	}
}
