// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package pivots_test

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// TestPivots_SnapshotRestoreParity verifies every cut, including warm-up and a masked gap.
func TestPivots_SnapshotRestoreParity(t *testing.T) {
	x := []float64{2, 1, 4, 4, 3, 1, 0, 5, 2, 1, 6, 3, 2, 1, 4, 2}
	m := []bool{true, true, true, true, true, false, true, true, true, true, true, true, true, true, true, true}
	o := pivots.Options{Left: 2, Right: 3}
	for cut := 0; cut <= len(x); cut++ {
		a := newStream(t, o)
		for j := 0; j < cut; j++ {
			push(t, a, x[j], m[j])
		}
		snap := a.Snapshot()
		b := newStream(t, o)
		if e := b.Restore(snap); e != nil {
			t.Fatal(e)
		}
		sameState(t, a.Snapshot(), b.Snapshot())
		if len(snap.Tail) > 0 {
			snap.Tail[0] = 999
		}
		for j := cut; j < len(x); j++ {
			mustEvents(t, push(t, a, x[j], m[j]), push(t, b, x[j], m[j]))
			sameState(t, a.Snapshot(), b.Snapshot())
		}
		if len(snap.Tail) > 0 && snap.Tail[0] != 999 {
			t.Fatal("aliased snapshot")
		}
	}
}

// TestStreamErrors verifies nil receivers, invalid state and transactional rejection.
func TestStreamErrors(t *testing.T) {
	var nilStream *pivots.Stream
	var zero pivots.Stream
	for _, s := range []*pivots.Stream{nilStream, &zero} {
		_, _, e := s.Push(1, true)
		mustErrorIs(t, e, pivots.ErrState)
		mustErrorIs(t, s.Restore(pivots.State{}), pivots.ErrState)
		if s.Snapshot().Version != 0 {
			t.Fatal("invalid snapshot")
		}
	}
	s := newStream(t, unit)
	push(t, s, 1, true)
	push(t, s, 3, true)
	before := s.Snapshot()
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		event, ok, e := s.Push(v, true)
		mustErrorIs(t, e, pivots.ErrNonFinite)
		if ok || event != (pivots.Event{}) {
			t.Fatal("error event")
		}
		sameState(t, s.Snapshot(), before)
	}
	bad := []pivots.State{{Version: 2, Options: unit}, {Version: 1, Options: pivots.Options{Left: 2, Right: 1}}, {Version: 1, Options: unit, Next: -1}, {Version: 1, Options: unit, Next: 1, Tail: []float64{1, 2}}, {Version: 1, Options: unit, Next: 3, Tail: []float64{1, 2, 3}}, {Version: 1, Options: unit, Next: 2, Tail: []float64{math.NaN()}}}
	for _, state := range bad {
		mustErrorIs(t, s.Restore(state), pivots.ErrState)
		sameState(t, s.Snapshot(), before)
	}
	mustEvents(t, push(t, s, 2, true), []pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: 3}})
	if e := s.Restore(pivots.State{Version: 1, Options: unit, Next: math.MaxInt64 - 1, Tail: []float64{1, 3}}); e != nil {
		t.Fatal(e)
	}
	mustEvents(t, push(t, s, 2, true), []pivots.Event{{Kind: pivots.Peak, Index: math.MaxInt64 - 2, KnownAt: math.MaxInt64 - 1, Value: 3}})
	before = s.Snapshot()
	for _, valid := range []bool{true, false} {
		_, _, e := s.Push(math.NaN(), valid)
		mustErrorIs(t, e, pivots.ErrRange)
		sameState(t, s.Snapshot(), before)
	}
}

// TestSteadyStateAllocations measures the warmed no-event path on a full plateau.
func TestSteadyStateAllocations(t *testing.T) {
	s := newStream(t, pivots.Options{Left: 64, Right: 64})
	for i := 0; i < 300; i++ {
		push(t, s, 1, true)
	}
	a := testing.AllocsPerRun(1000, func() {
		_, ok, e := s.Push(1, true)
		if e != nil || ok {
			t.Fatal("plateau")
		}
	})
	if a != 0 {
		t.Fatalf("allocs=%g", a)
	}
}

// TestSnapshotCanonicalZeroAndOwnership proves two-way detachment and exact signed-zero policy.
func TestSnapshotCanonicalZeroAndOwnership(t *testing.T) {
	s := newStream(t, unit)
	state := pivots.State{Version: 1, Options: unit, Next: 2, Tail: []float64{-1, math.Copysign(0, -1)}}
	if err := s.Restore(state); err != nil {
		t.Fatal(err)
	}
	snapshot := s.Snapshot()
	if math.Signbit(snapshot.Tail[1]) {
		t.Fatal("snapshot did not canonicalize zero")
	}
	state.Tail[0] = 999
	mustEvents(t, push(t, s, -1, true), []pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2}})
	if snapshot.Tail[0] != -1 || snapshot.Tail[1] != 0 {
		t.Fatal("push mutated detached snapshot")
	}
	snapshot.Tail[1] = 888
	mustEvents(t, push(t, s, 1, true), []pivots.Event{{Kind: pivots.Trough, Index: 2, KnownAt: 3, Value: -1}})
	push(t, s, math.Inf(-1), false)
	checkTail(t, s.Snapshot(), []float64{0, 0, 0, 0, math.NaN()}, []bool{true, true, true, true, false}, unit)
}

// TestPivots_WrappedQueuesAndRepeatedRestore verifies long histories beyond every
// tested ring capacity. Both extrema queues must preserve ties after wrap and replay.
func TestPivots_WrappedQueuesAndRepeatedRestore(t *testing.T) {
	x, mask := adversarialHistory()
	for _, opts := range []pivots.Options{
		{Left: 1, Right: 1}, {Left: 1, Right: 64}, {Left: 64, Right: 1},
		{Left: 64, Right: 64}, {Left: 17, Right: 31},
	} {
		// Establish an independent full-history ledger, not merely batch/stream agreement.
		want := oracle(x, mask, opts)
		golden(t, x, mask, opts, want)
		stream := newStream(t, opts)
		ledger := make([]pivots.Event, 0, len(want))
		for j, value := range x {
			// An error inside a full, wrapped window must leave future events unchanged.
			if j%97 == 0 {
				before := stream.Snapshot()
				event, ok, err := stream.Push(math.Inf(-1), true)
				mustErrorIs(t, err, pivots.ErrNonFinite)
				if ok || event != (pivots.Event{}) {
					t.Fatal("rejected observation published an event")
				}
				sameState(t, stream.Snapshot(), before)
			}
			got := push(t, stream, value, mask[j])
			mustEvents(t, got, timeOracle(x, mask, opts, j))
			ledger = append(ledger, got...)
			// Rebuild on both sides of gap transitions and periodically in a wrapped ring.
			if j%53 == 0 || !mask[j] || (j > 0 && !mask[j-1]) {
				state := stream.Snapshot()
				checkTail(t, state, x[:j+1], mask[:j+1], opts)
				restored := newStream(t, opts)
				if err := restored.Restore(state); err != nil {
					t.Fatal(err)
				}
				sameState(t, restored.Snapshot(), state)
				// Mutating a caller snapshot after Restore must not alter its continuation.
				if len(state.Tail) != 0 {
					state.Tail[0] = math.NaN()
				}
				stream = restored
			}
		}
		mustEvents(t, ledger, want)
		checkTail(t, stream.Snapshot(), x, mask, opts)
	}
}

// TestStream_ExhaustedCheckpointGapAndReplacement proves the counter limit on
// both valid and masked final observations, then verifies a valid empty replacement.
func TestStream_ExhaustedCheckpointGapAndReplacement(t *testing.T) {
	for _, valid := range []bool{true, false} {
		s := newStream(t, unit)
		state := pivots.State{Version: 1, Options: unit, Next: math.MaxInt64 - 1, Tail: []float64{1, 4}}
		if err := s.Restore(state); err != nil {
			t.Fatal(err)
		}
		got := push(t, s, 2, valid)
		if valid {
			mustEvents(t, got, []pivots.Event{{Kind: pivots.Peak, Index: math.MaxInt64 - 2, KnownAt: math.MaxInt64 - 1, Value: 4}})
		} else {
			mustEvents(t, got, nil)
			mustEqualInt(t, len(s.Snapshot().Tail), 0, "final gap tail")
		}
		exhausted := s.Snapshot()
		if exhausted.Next != math.MaxInt64 {
			t.Fatalf("counter did not reach the representable terminal state: %+v", exhausted)
		}
		resumed := newStream(t, unit)
		if err := resumed.Restore(exhausted); err != nil {
			t.Fatal(err)
		}
		for _, flag := range []bool{true, false} {
			event, ok, err := resumed.Push(math.NaN(), flag)
			mustErrorIs(t, err, pivots.ErrRange)
			if ok || event != (pivots.Event{}) {
				t.Fatal("exhausted stream published an event")
			}
			sameState(t, resumed.Snapshot(), exhausted)
		}
		// Explicit replacement is permitted; Restore is not restricted to advancing offsets.
		if err := resumed.Restore(pivots.State{Version: 1, Options: unit}); err != nil {
			t.Fatal(err)
		}
		checkTail(t, resumed.Snapshot(), nil, nil, unit)
		for j, value := range []float64{1, 4, 2} {
			mustEvents(t, push(t, resumed, value, true), timeOracle([]float64{1, 4, 2}, nil, unit, j))
		}
	}
}

// TestStream_AllocationsWithConfirmedEvents checks the value-returning hot path
// independently of the plateau regime; every measured step emits a strict event.
func TestStream_AllocationsWithConfirmedEvents(t *testing.T) {
	s := newStream(t, unit)
	for _, value := range []float64{0, 1, 0, 1, 0, 1} {
		push(t, s, value, true)
	}
	var next float64
	allocs := testing.AllocsPerRun(1000, func() {
		_, ok, err := s.Push(next, true)
		if !ok || err != nil {
			t.Fatalf("expected a confirmed event: ok=%t err=%v", ok, err)
		}
		next = 1 - next
	})
	if allocs != 0 {
		t.Fatalf("event-rich steady-state allocations=%g", allocs)
	}
}

// TestStream_JSONRoundTrip checks the exact value-domain boundary and absolute
// coordinates through the public State carrier, including signed zero normalization.
func TestStream_JSONRoundTrip(t *testing.T) {
	opts := pivots.Options{Left: 2, Right: 2}
	a := newStream(t, opts)
	state := pivots.State{Version: 1, Options: opts, Next: math.MaxInt64 - 3,
		Tail: []float64{-math.MaxFloat64, -math.SmallestNonzeroFloat64, math.Copysign(0, -1), math.SmallestNonzeroFloat64}}
	if err := a.Restore(state); err != nil {
		t.Fatal(err)
	}
	canonical := a.Snapshot()
	encoded, err := json.Marshal(canonical)
	if err != nil {
		t.Fatal(err)
	}
	var decoded pivots.State
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	sameState(t, decoded, canonical)
	b := newStream(t, opts)
	if err := b.Restore(decoded); err != nil {
		t.Fatal(err)
	}
	encodedAgain, err := json.Marshal(b.Snapshot())
	if err != nil {
		t.Fatal(err)
	}
	mustEqualString(t, string(encodedAgain), string(encoded), "same-toolchain snapshot encoding")
	// Continue from the exact large absolute index, then verify range rejection.
	for _, v := range []float64{math.MaxFloat64, 0, -1} {
		mustEvents(t, push(t, a, v, true), push(t, b, v, true))
		sameState(t, a.Snapshot(), b.Snapshot())
	}
	_, _, err = b.Push(0, true)
	mustErrorIs(t, err, pivots.ErrRange)
}
