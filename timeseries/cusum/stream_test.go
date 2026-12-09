// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public chronological detector contract.
// Fixtures and checks are self-contained; no internal test exports or reflection are used.

package cusum_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/lvlath/go/timeseries/cusum"
)

// TestCUSUM_UnderflowScaleErrRange checks quotient overflow for tiny positive scale and a retry at the unconsumed index.
func TestCUSUM_UnderflowScaleErrRange(t *testing.T) {
	s := newStream(t, cusum.Options{Scale: math.SmallestNonzeroFloat64, Threshold: 1})
	before := s.Snapshot()
	e, ok, err := s.Push(math.MaxFloat64, true)
	mustErrorIs(t, err, cusum.ErrRange)
	if ok || e != (cusum.Event{}) {
		t.Fatal(e, ok)
	}
	assertState(t, s.Snapshot(), before)
	e, ok, err = s.Push(0, true)
	if err != nil || ok || e != (cusum.Event{}) || s.Snapshot().Next != 1 {
		t.Fatal(e, ok, err, s.Snapshot())
	}
}

// TestCUSUM_MaskedNaNPayloadIgnored checks masked non-finite payloads, index consumption, and fresh post-gap accumulation.
func TestCUSUM_MaskedNaNPayloadIgnored(t *testing.T) {
	s := newStream(t, goldenOptions())
	replay(t, s, []float64{1, 2}, nil)
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		e, ok, err := s.Push(v, false)
		if err != nil || ok || e != (cusum.Event{}) {
			t.Fatal(e, ok, err)
		}
		st := s.Snapshot()
		if st.Positive != 0 || st.Negative != 0 {
			t.Fatal(st)
		}
	}
	if s.Snapshot().Next != 5 {
		t.Fatal(s.Snapshot())
	}
	if e, ok, err := s.Push(2, true); err != nil || ok || e != (cusum.Event{}) {
		t.Fatal(e, ok, err)
	}
}

// TestCUSUM_SnapshotRestoreRoundTrip compares all split points and per-row restoration against uninterrupted replay.
func TestCUSUM_SnapshotRestoreRoundTrip(t *testing.T) {
	x, mask := marketFixture(160)
	o := goldenOptions()
	want := mustDetect(t, x, mask, o)
	whole := newStream(t, o)
	assertEvents(t, replay(t, whole, x, mask), want)
	for cut := 0; cut <= len(x); cut++ {
		a := newStream(t, o)
		got := replay(t, a, x[:cut], mask[:cut])
		b := newStream(t, o)
		if err := b.Restore(a.Snapshot()); err != nil {
			t.Fatal(err)
		}
		got = append(got, replay(t, b, x[cut:], mask[cut:])...)
		assertEvents(t, got, want)
		assertState(t, b.Snapshot(), whole.Snapshot())
	}
	a := newStream(t, o)
	b := newStream(t, o)
	for i, v := range x {
		ea, oka, erra := a.Push(v, mask[i])
		eb, okb, errb := b.Push(v, mask[i])
		if erra != nil || errb != nil || oka != okb || !equalEvent(ea, eb) {
			t.Fatal(i, ea, eb, erra, errb)
		}
		assertState(t, b.Snapshot(), a.Snapshot())
		saved := b.Snapshot()
		b = newStream(t, o)
		if err := b.Restore(saved); err != nil {
			t.Fatal(err)
		}
		assertState(t, b.Snapshot(), saved)
	}
}

// TestCUSUM_RestoreTamperValidation rejects corrupt snapshots without altering committed bits or subsequent replay.
func TestCUSUM_RestoreTamperValidation(t *testing.T) {
	s := newStream(t, goldenOptions())
	replay(t, s, []float64{2}, nil)
	before := s.Snapshot()
	edits := []func(*cusum.State){func(st *cusum.State) { st.Version = 2 }, func(st *cusum.State) { st.Options.Scale = 0 }, func(st *cusum.State) { st.Options.Center = 1 }, func(st *cusum.State) { st.Next = -1 }, func(st *cusum.State) { st.Next = 0 }, func(st *cusum.State) { st.Positive = st.Options.Threshold }, func(st *cusum.State) { st.Negative = st.Options.Threshold }, func(st *cusum.State) { st.Positive = math.NaN() }, func(st *cusum.State) { st.Negative = math.Inf(-1) }, func(st *cusum.State) { st.Positive = -1 }, func(st *cusum.State) { st.Negative = -1 }}
	for _, edit := range edits {
		st := before
		edit(&st)
		mustErrorIs(t, s.Restore(st), cusum.ErrState)
		assertState(t, s.Snapshot(), before)
	}
	baseline := newStream(t, goldenOptions())
	if err := baseline.Restore(before); err != nil {
		t.Fatal(err)
	}
	assertEvents(t, replay(t, s, []float64{2, -2, -2}, nil), replay(t, baseline, []float64{2, -2, -2}, nil))
}

// TestCUSUM_StateCanonicalizationAndExhaustion checks signed-zero canonicalization, simultaneous evidence, and absolute counter exhaustion.
func TestCUSUM_StateCanonicalizationAndExhaustion(t *testing.T) {
	negzero := math.Copysign(0, -1)
	o := cusum.Options{Center: negzero, Scale: 1, Allowance: negzero, Threshold: 4}
	s := newStream(t, o)
	st := s.Snapshot()
	if math.Signbit(st.Options.Center) || math.Signbit(st.Options.Allowance) {
		t.Fatal(st)
	}
	st.Options = o
	st.Positive = negzero
	st.Negative = negzero
	if err := s.Restore(st); err != nil {
		t.Fatal(err)
	}
	if math.Signbit(s.Snapshot().Positive) || math.Signbit(s.Snapshot().Negative) {
		t.Fatal(s.Snapshot())
	}
	replay(t, s, []float64{2, -1}, nil)
	st = s.Snapshot()
	if st.Positive != 1 || st.Negative != 1 {
		t.Fatal(st)
	}
	if err := s.Restore(st); err != nil {
		t.Fatal(err)
	}
	st.Next = math.MaxInt64 - 1
	if err := s.Restore(st); err != nil {
		t.Fatal(err)
	}
	replay(t, s, []float64{0}, nil)
	before := s.Snapshot()
	if before.Next != math.MaxInt64 {
		t.Fatal(before)
	}
	for _, valid := range []bool{true, false} {
		e, ok, err := s.Push(math.NaN(), valid)
		mustErrorIs(t, err, cusum.ErrRange)
		if ok || e != (cusum.Event{}) {
			t.Fatal(e, ok)
		}
		assertState(t, s.Snapshot(), before)
	}
}

// TestCUSUM_NilAndZeroReceiver anchors nil-safe mutation rejection and the zero snapshot policy.
func TestCUSUM_NilAndZeroReceiver(t *testing.T) {
	for _, s := range []*cusum.Stream{nil, {}} {
		e, ok, err := s.Push(1, true)
		mustErrorIs(t, err, cusum.ErrInput)
		if e != (cusum.Event{}) || ok {
			t.Fatal(e, ok)
		}
		mustErrorIs(t, s.Restore(cusum.State{}), cusum.ErrInput)
		assertState(t, s.Snapshot(), cusum.State{})
	}
}

// TestCUSUM_PushAtomicValueAndAccumulatorRange checks indexed diagnostics and unchanged committed bits for value and positive range failures.
func TestCUSUM_PushAtomicValueAndAccumulatorRange(t *testing.T) {
	m := math.MaxFloat64
	for _, sign := range []float64{1, -1} {
		s := newStream(t, cusum.Options{Scale: 1, Threshold: m})
		replay(t, s, []float64{sign * m / 2}, nil)
		before := s.Snapshot()
		for _, c := range []struct {
			x   float64
			err error
		}{{math.NaN(), cusum.ErrValue}, {math.Inf(1), cusum.ErrValue}, {sign * m, cusum.ErrRange}} {
			e, ok, err := s.Push(c.x, true)
			mustErrorIs(t, err, c.err)
			if ok || e != (cusum.Event{}) {
				t.Fatal(e, ok)
			}
			if !strings.Contains(err.Error(), fmt.Sprintf("index %d", before.Next)) {
				t.Fatal("missing index diagnostic", err)
			}
			assertState(t, s.Snapshot(), before)
		}
		reference := newStream(t, before.Options)
		if err := reference.Restore(before); err != nil {
			t.Fatal(err)
		}
		assertEvents(t, replay(t, s, []float64{sign * m / 2}, nil), replay(t, reference, []float64{sign * m / 2}, nil))
	}
}

// TestStream_ZeroAllocsPush measures heap allocations on successful ordinary, masked, and exact-arithmetic paths.
func TestStream_ZeroAllocsPush(t *testing.T) {
	for _, c := range []struct {
		o     cusum.Options
		x     float64
		valid bool
	}{{goldenOptions(), 1.25, true}, {cusum.Options{Center: -math.MaxFloat64, Scale: math.MaxFloat64, Threshold: 2}, math.MaxFloat64, true}, {cusum.Options{Scale: 1, Allowance: math.MaxFloat64, Threshold: math.MaxFloat64}, -math.MaxFloat64, true}, {goldenOptions(), math.NaN(), false}, {cusum.Options{Scale: 1, Allowance: 0.1, Threshold: 1}, 0.3, true}} {
		s := newStream(t, c.o)
		var err error
		n := testing.AllocsPerRun(1000, func() { _, _, err = s.Push(c.x, c.valid) })
		if err != nil || n != 0 {
			t.Fatalf("opts %+v allocs=%g error=%v", c.o, n, err)
		}
	}
}

// TestCUSUM_IndependentConcurrent runs independent readers on a shared immutable fixture and compares detached outputs.
func TestCUSUM_IndependentConcurrent(t *testing.T) {
	x, mask := marketFixture(500)
	o := goldenOptions()
	want := mustDetect(t, x, mask, o)
	var wg sync.WaitGroup
	type outcome struct {
		events []cusum.Event
		err    error
	}
	ch := make(chan outcome, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, err := cusum.Detect(context.Background(), x, mask, o)
			ch <- outcome{out, err}
		}()
	}
	wg.Wait()
	close(ch)
	for c := range ch {
		if c.err != nil {
			t.Fatal(c.err)
		}
		assertEvents(t, c.events, want)
	}
}

// TestCUSUM_MaskedPayloadDualReset checks that every gap erases both simultaneously
// positive accumulators, including signaling-NaN payloads and signed infinities.
func TestCUSUM_MaskedPayloadDualReset(t *testing.T) {
	for _, payload := range []float64{math.Float64frombits(0x7ff0000000000001), math.Float64frombits(0xfff0000000000001), math.Inf(1), math.Inf(-1), math.MaxFloat64, math.Copysign(0, -1)} {
		s := newStream(t, cusum.Options{Scale: 1, Threshold: 4})
		replay(t, s, []float64{2, -1}, nil)
		before := s.Snapshot()
		if before.Positive != 1 || before.Negative != 1 {
			t.Fatal("fixture lacks simultaneous evidence", before)
		}
		e, ok, err := s.Push(payload, false)
		mustErrorIs(t, err, nil)
		if ok || e != (cusum.Event{}) {
			t.Fatal(e, ok)
		}
		before.Next++
		before.Positive, before.Negative = 0, 0
		assertState(t, s.Snapshot(), before)
	}
}

// TestCUSUM_StateJSONRoundTrip verifies exact float bits and int64 offsets through
// Go's typed JSON encoding, including a subnormal scale and an exhausted index.
func TestCUSUM_StateJSONRoundTrip(t *testing.T) {
	type envelope struct {
		Source      string
		Calibration string
		State       cusum.State
	}
	const source, revision = "plant-7/pump-2", "calibration-2026-01"
	for _, o := range []cusum.Options{
		{Center: -math.MaxFloat64, Scale: math.SmallestNonzeroFloat64, Allowance: math.Nextafter(1, 2), Threshold: math.MaxFloat64},
		{Center: math.Copysign(0, -1), Scale: 1, Allowance: math.Copysign(0, -1), Threshold: 4},
	} {
		s := newStream(t, o)
		st := s.Snapshot()
		st.Next = math.MaxInt64
		st.Positive = math.Nextafter(o.Threshold, 0)
		st.Negative = math.SmallestNonzeroFloat64
		mustErrorIs(t, s.Restore(st), nil)
		wire, err := json.Marshal(envelope{Source: source, Calibration: revision, State: s.Snapshot()})
		mustErrorIs(t, err, nil)
		var decoded envelope
		mustErrorIs(t, json.Unmarshal(wire, &decoded), nil)
		mustEqualString(t, decoded.Source, source, "source identity")
		mustEqualString(t, decoded.Calibration, revision, "calibration identity")
		assertState(t, decoded.State, s.Snapshot())
		restarted, err := cusum.NewFromState(decoded.State)
		mustErrorIs(t, err, nil)
		assertState(t, restarted.Snapshot(), s.Snapshot())
		_, _, err = restarted.Push(0, false)
		mustErrorIs(t, err, cusum.ErrRange)
		assertState(t, restarted.Snapshot(), s.Snapshot())
	}
}

// TestCUSUM_AccumulatorRoundedRangeBoundary distinguishes exact values just
// beyond MaxFloat64 that still round to a finite score from true rounded overflow.
func TestCUSUM_AccumulatorRoundedRangeBoundary(t *testing.T) {
	for _, sign := range []float64{1, -1} {
		for _, prior := range []float64{0x1p969, 0x1p970, 0x1p971} {
			s := newStream(t, cusum.Options{Scale: 1, Threshold: math.MaxFloat64})
			st := s.Snapshot()
			st.Next = 7
			if sign > 0 {
				st.Positive = prior
			} else {
				st.Negative = prior
			}
			mustErrorIs(t, s.Restore(st), nil)
			compareOracle(t, s, sign*math.MaxFloat64, true)
		}
	}
}
