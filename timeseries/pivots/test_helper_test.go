// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package pivots_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// mustErrorIs classifies sentinel identity and context errors without string matching.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v want %v", err, target)
	}
}

// mustEvents compares sparse coordinates, kinds and every float64 bit, including signed zero.
func mustEvents(t *testing.T, got, want []pivots.Event) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("events=%v want %v", got, want)
	}
	for i, g := range got {
		w := want[i]
		if g != w || math.Float64bits(g.Value) != math.Float64bits(w.Value) {
			t.Fatalf("event %d: %+v want %+v", i, g, w)
		}
	}
}

// newStream constructs a valid independent receiver or fails the calling test immediately.
func newStream(t *testing.T, o pivots.Options) *pivots.Stream {
	t.Helper()
	s, e := pivots.New(o)
	if e != nil {
		t.Fatal(e)
	}
	return s
}

// push checks the full successful Push protocol and adapts a single event to a test slice.
func push(t *testing.T, s *pivots.Stream, v float64, valid bool) []pivots.Event {
	t.Helper()
	e, ok, err := s.Push(v, valid)
	if err != nil {
		t.Fatal(err)
	}
	if ok {
		return []pivots.Event{e}
	}
	if e != (pivots.Event{}) {
		t.Fatal("nonzero absent event")
	}
	return nil
}

// sameState compares every continuation field and exact tail bits, not physical queue layout.
func sameState(t *testing.T, a, b pivots.State) {
	t.Helper()
	mustEqualBool(t, a.Tail == nil, b.Tail == nil, "tail nilability")
	if a.Version != b.Version || a.Options != b.Options || a.Next != b.Next || len(a.Tail) != len(b.Tail) {
		t.Fatalf("state=%+v want %+v", a, b)
	}
	for i, v := range a.Tail {
		if math.Float64bits(v) != math.Float64bits(b.Tail[i]) {
			t.Fatal("tail mismatch")
		}
	}
}

// oracle scans by center, independently of queues and streaming update order.
func oracle(x []float64, mask []bool, o pivots.Options) []pivots.Event {
	out := []pivots.Event{}
	for i := o.Left; i < len(x)-o.Right; i++ {
		hi, lo := true, true
		for k := i - o.Left; k <= i+o.Right; k++ {
			if mask != nil && !mask[k] {
				hi, lo = false, false
				break
			}
			if k != i {
				hi = hi && x[i] > x[k]
				lo = lo && x[i] < x[k]
			}
		}
		v := x[i]
		if v == 0 {
			v = 0
		}
		if hi {
			out = append(out, pivots.Event{Kind: pivots.Peak, Index: int64(i), KnownAt: int64(i + o.Right), Value: v})
		}
		if lo {
			out = append(out, pivots.Event{Kind: pivots.Trough, Index: int64(i), KnownAt: int64(i + o.Right), Value: v})
		}
	}
	return out
}

// timeOracle checks each prefix by ranking the candidate in its closed window.
func timeOracle(x []float64, mask []bool, o pivots.Options, j int) []pivots.Event {
	w := o.Left + o.Right + 1
	if j+1 < w {
		return nil
	}
	i := j - o.Right
	less, greater := 0, 0
	for k := j - w + 1; k <= j; k++ {
		if mask != nil && !mask[k] {
			return nil
		}
		if x[k] < x[i] {
			less++
		}
		if x[k] > x[i] {
			greater++
		}
	}
	var kind pivots.Kind
	if less == w-1 {
		kind = pivots.Peak
	} else if greater == w-1 {
		kind = pivots.Trough
	} else {
		return nil
	}
	v := x[i]
	if v == 0 {
		v = 0
	}
	return []pivots.Event{{Kind: kind, Index: int64(i), KnownAt: int64(j), Value: v}}
}

// checkTail computes the continuation suffix independently from the original
// mask and coordinates; comparing two snapshots alone can hide shared bugs.
func checkTail(t *testing.T, state pivots.State, x []float64, m []bool, o pivots.Options) {
	t.Helper()
	start := len(x)
	for start > 0 && len(x)-start < o.Left+o.Right && (m == nil || m[start-1]) {
		start--
	}
	want := pivots.State{Version: 1, Options: o, Next: int64(len(x)), Tail: append([]float64{}, x[start:]...)}
	for i, v := range want.Tail {
		if v == 0 {
			want.Tail[i] = 0
		}
	}
	sameState(t, state, want)
}

// unit is the smallest admitted strict window, used only in tests.
var unit = pivots.Options{Left: 1, Right: 1}

// golden compares a batch to an explicit fixture and anchors non-nil empty success.
func golden(t *testing.T, x []float64, m []bool, o pivots.Options, want []pivots.Event) {
	t.Helper()
	got, err := pivots.Detect(context.Background(), x, m, o)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil {
		t.Fatal("nil success")
	}
	mustEvents(t, got, want)
}

// countedContext cancels on a deterministic polling boundary without a timer.
type countedContext struct {
	context.Context
	calls, stop int
	cancel      context.CancelFunc
}

// Err cancels at the selected logical poll and delegates the resulting error classification.
func (c *countedContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

// checkCuts compares every batch prefix with the independently ranked stream,
// then restores at every split and compares the entire future event suffix.
func checkCuts(ctx context.Context, t *testing.T, x []float64, m []bool, o pivots.Options) {
	t.Helper()
	want := oracle(x, m, o)
	a, b := newStream(t, o), newStream(t, o)
	published := 0
	for cut := 0; cut <= len(x); cut++ {
		prefix, err := pivots.Detect(ctx, x[:cut], m[:cut], o)
		if err != nil {
			t.Fatal(err)
		}
		mustEvents(t, prefix, want[:published])
		state := a.Snapshot()
		checkTail(t, state, x[:cut], m[:cut], o)
		if err := b.Restore(state); err != nil {
			t.Fatal(err)
		}
		seen := published
		for j := cut; j < len(x); j++ {
			got := push(t, b, x[j], m[j])
			mustEvents(t, got, timeOracle(x, m, o, j))
			if len(got) != 0 {
				if seen >= len(want) {
					t.Fatal("extra event after restore")
				}
				mustEvents(t, got, want[seen:seen+1])
				seen++
			}
		}
		if seen != len(want) {
			t.Fatal("missing event after restore")
		}
		if cut < len(x) {
			got := push(t, a, x[cut], m[cut])
			mustEvents(t, got, timeOracle(x, m, o, cut))
			published += len(got)
		}
	}
}

// directionalFacade pairs a public projection with its independent expected kind.
// Test expectations never derive their classification from the production projection.
type directionalFacade struct {
	kind   pivots.Kind
	detect func(context.Context, []float64, []bool, pivots.Options) ([]pivots.Event, error)
}

// directionalFacades enumerates the fixed public projections in deterministic order.
func directionalFacades() []directionalFacade {
	return []directionalFacade{{kind: pivots.Peak, detect: pivots.DetectPeaks}, {kind: pivots.Trough, detect: pivots.DetectTroughs}}
}

// selectOracleKind derives a stable expected subsequence from the independent oracle.
// It does not call either production projection or share its compaction buffer.
func selectOracleKind(events []pivots.Event, kind pivots.Kind) []pivots.Event {
	out := make([]pivots.Event, 0)
	for _, event := range events {
		if event.Kind == kind {
			out = append(out, event)
		}
	}
	return out
}

// countingContext provides a deterministic cancellation trigger at a logical poll.
// With a large stop it measures the actual number of calls without a wall-clock timer.
func countingContext(t *testing.T, stop int) (*countedContext, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	return &countedContext{Context: ctx, stop: stop, cancel: cancel}, cancel
}

// nilableResult mirrors the method set of core.Nilable (one IsNil() bool method).
// Structural typing lets this scalar package test nilability without importing graph storage.
type nilableResult interface {
	IsNil() bool
}

// The external package checks the exact method set at compile time.
var _ nilableResult = (*pivots.Result)(nil)

// isNilLike checks only the supported nil interface and explicit nilable protocol.
// Arbitrary typed-nil interfaces are not introspected or guessed via reflection.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if n, ok := value.(nilableResult); ok {
		return n.IsNil()
	}
	return false
}

// mustNilState distinguishes a typed nil result from an allocated empty artifact.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool verifies an exact protocol flag with the caller's operation label.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt verifies counts and lengths without float conversion or reflection.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString verifies an exact serialization or deterministic report field.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// adversarialHistory builds long runs that stress front multiplicities, strict
// domination, ring wraparound, exact floating-point ordering and gap resets.
// The deterministic fixture includes long plateaus larger than the tested windows.
func adversarialHistory() ([]float64, []bool) {
	const block = 257 // Exceeds W=129 and crosses the batch cancellation stride.
	palette := []float64{-math.MaxFloat64, -1, -math.SmallestNonzeroFloat64,
		math.Copysign(0, -1), 0, math.SmallestNonzeroFloat64, 1, math.MaxFloat64}
	x := make([]float64, 12*block)
	mask := make([]bool, len(x))
	for i := range x {
		mask[i] = true
		k := i % block
		switch i / block {
		case 0, 6:
			x[i] = 3 // Full tie runs survive for more than one complete window.
		case 1, 7:
			x[i] = float64(block - k) // Expiration promotes successive maximum runs.
		case 2, 8:
			x[i] = float64(k) // Reverse dominance and expiration pressure.
		case 3, 9:
			x[i] = float64((k/5)%9 - 4) // Repeated plateaus at successively different levels.
		case 4, 10:
			x[i] = palette[(k*13+k/7)%len(palette)]
		default:
			x[i] = float64(k%17 - 8)
			if k == 0 || k == block/2 || k == block/2+1 || k == block-1 {
				mask[i], x[i] = false, math.NaN() // Gap at start, adjacent gaps and final gap.
			}
		}
	}
	return x, mask
}

// replayReport carries only detached artifacts and errors from a worker.
// The owning test goroutine performs all assertions and error reporting.
type replayReport struct {
	batch, stream []pivots.Event
	state         pivots.State
	err           error
}

// replayIndependent executes one batch and one independent stream over read-only inputs.
// It never invokes testing.T from a worker goroutine.
func replayIndependent(ctx context.Context, x []float64, mask []bool, opts pivots.Options) replayReport {
	batch, err := pivots.Detect(ctx, x, mask, opts)
	if err != nil {
		return replayReport{err: err}
	}
	s, err := pivots.New(opts)
	if err != nil {
		return replayReport{err: err}
	}
	stream := make([]pivots.Event, 0, len(batch))
	for j, v := range x {
		event, ok, err := s.Push(v, mask[j])
		if err != nil {
			return replayReport{err: err}
		}
		if ok {
			stream = append(stream, event)
		}
	}
	return replayReport{batch: batch, stream: stream, state: s.Snapshot()}
}
