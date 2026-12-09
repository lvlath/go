// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package pivots_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// TestPivots_BasicExtrema anchors the first possible confirmation and the incomplete right edge.
func TestPivots_BasicExtrema(t *testing.T) {
	golden(t, []float64{1, 3, 2, 0, 4}, nil, unit, []pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: 3}, {Kind: pivots.Trough, Index: 3, KnownAt: 4}})
	golden(t, []float64{1, 3}, nil, unit, nil)
}

// TestPivots_PlateauStrictExclusion rejects equal competitors on both sides of a window.
func TestPivots_PlateauStrictExclusion(t *testing.T) {
	golden(t, []float64{1, 3, 3, 2}, nil, unit, nil)
	golden(t, []float64{1, -3, -3, 2}, nil, unit, nil)
}

// TestPivots_AsymmetricWindow separates lookback length from actual confirmation lag.
func TestPivots_AsymmetricWindow(t *testing.T) {
	golden(t, []float64{0, 1, 3, 2, 2}, nil, pivots.Options{Left: 2, Right: 1}, []pivots.Event{{Kind: pivots.Peak, Index: 2, KnownAt: 3, Value: 3}})
}

// TestPivots_MaskedGaps requires a full new valid window without compressing time.
func TestPivots_MaskedGaps(t *testing.T) {
	golden(t, []float64{1, 3, math.NaN(), 1, 3, 0}, []bool{true, true, false, true, true, true}, unit, []pivots.Event{{Kind: pivots.Peak, Index: 4, KnownAt: 5, Value: 3}})
}

// TestPivots_SubnormalPrecision verifies exact ordering at both tiny and extreme values.
func TestPivots_SubnormalPrecision(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	golden(t, []float64{-tiny, math.Copysign(0, -1), -tiny}, nil, unit, []pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2}})
	golden(t, []float64{math.MaxFloat64, -math.MaxFloat64, math.MaxFloat64}, nil, unit, []pivots.Event{{Kind: pivots.Trough, Index: 1, KnownAt: 2, Value: -math.MaxFloat64}})
}

// TestResult_IsNilInterface distinguishes typed nil, successful empty and allocated zero Result.
func TestResult_IsNilInterface(t *testing.T) {
	var r *pivots.Result
	var n nilableResult = r
	if !n.IsNil() {
		t.Fatal("typed nil")
	}
	r, e := pivots.DetectResult(context.Background(), nil, nil, unit)
	if e != nil || r.IsNil() || r.Events == nil {
		t.Fatalf("empty=%v %v", r, e)
	}
}

// TestValidation checks the canonical batch admission sequence and nil-on-error law.
func TestValidation(t *testing.T) {
	ctx := context.Background()
	c, cancel := context.WithCancel(ctx)
	cancel()
	cases := []struct {
		ctx context.Context
		x   []float64
		m   []bool
		o   pivots.Options
		err error
	}{{nil, nil, nil, pivots.Options{}, pivots.ErrNilContext}, {c, nil, nil, pivots.Options{}, context.Canceled}, {ctx, nil, nil, pivots.Options{}, pivots.ErrOption}, {ctx, nil, nil, pivots.Options{Left: 1}, pivots.ErrOption}, {ctx, nil, nil, pivots.Options{Left: math.MaxInt, Right: 1}, pivots.ErrOption}, {ctx, []float64{math.NaN()}, []bool{}, unit, pivots.ErrShape}, {ctx, []float64{math.NaN()}, nil, unit, pivots.ErrNonFinite}, {ctx, []float64{math.Inf(1)}, nil, unit, pivots.ErrValue}, {ctx, []float64{math.Inf(-1)}, nil, unit, pivots.ErrNonFinite}}
	for _, c := range cases {
		r, e := pivots.DetectResult(c.ctx, c.x, c.m, c.o)
		mustErrorIs(t, e, c.err)
		if r != nil {
			t.Fatal("partial result")
		}
		v, e := pivots.Detect(c.ctx, c.x, c.m, c.o)
		mustErrorIs(t, e, c.err)
		if v != nil {
			t.Fatal("partial slice")
		}
	}
	s, e := pivots.New(pivots.Options{})
	mustErrorIs(t, e, pivots.ErrOption)
	if s != nil {
		t.Fatal("invalid stream")
	}
	golden(t, []float64{math.Inf(1)}, []bool{false}, unit, nil)
}

// TestCancellation rejects every logical poll of empty, all-warm-up and full
// histories, including the final computation boundary after events were accumulated.
func TestCancellation(t *testing.T) {
	for _, n := range []int{0, 2, 600} {
		x := make([]float64, n)
		for i := range x {
			x[i] = float64(i % 2)
		}
		probe, release := countingContext(t, math.MaxInt)
		if _, err := pivots.Detect(probe, x, nil, unit); err != nil {
			release()
			t.Fatal(err)
		}
		release()
		// The specification requires at least one check per 256-observation block,
		// plus entry and phase completion. A regression to sparse polling must fail.
		const stride = 256
		blocks := (n + stride - 1) / stride
		minimumPolls := 2 + blocks
		if n >= 3 {
			minimumPolls += blocks + 1
		}
		if probe.calls < minimumPolls {
			t.Fatalf("n=%d: only %d context polls, want at least %d", n, probe.calls, minimumPolls)
		}
		for boundary := 1; boundary <= probe.calls; boundary++ {
			ctx, cancel := countingContext(t, boundary)
			result, err := pivots.DetectResult(ctx, x, nil, unit)
			cancel()
			mustErrorIs(t, err, context.Canceled)
			mustNilState(t, result, true, "canceled canonical batch")
			ctx, cancel = countingContext(t, boundary)
			events, err := pivots.Detect(ctx, x, nil, unit)
			cancel()
			mustErrorIs(t, err, context.Canceled)
			if events != nil {
				t.Fatal("canceled slice projection published events")
			}
		}
	}
}

// TestPivots_OversizedWindowNoAlloc checks lazy admission for both batch and stream.
func TestPivots_OversizedWindowNoAlloc(t *testing.T) {
	o := pivots.Options{Left: 1_000_000_000, Right: 1_000_000_000}
	x := []float64{1, 2, 3, 2, 1}
	golden(t, x, nil, o, nil)
	a := testing.AllocsPerRun(100, func() {
		r, e := pivots.Detect(context.Background(), x, nil, o)
		if e != nil || len(r) != 0 {
			t.Fatal("oversized window")
		}
	})
	if a > 1 {
		t.Fatalf("allocs=%g", a)
	}
	s := newStream(t, o)
	for _, v := range x {
		mustEvents(t, push(t, s, v, true), nil)
	}
	if len(s.Snapshot().Tail) != 5 {
		t.Fatal("lost tail")
	}
}

// TestPivots_FutureMutationInvariance changes the complete unseen suffix, including
// validity flags, without changing any earlier eligible event.
func TestPivots_FutureMutationInvariance(t *testing.T) {
	x := []float64{1, 4, 2, 0, 5, 2, 7, 1, 8, 0, 3, 1}
	o := pivots.Options{Left: 2, Right: 2}
	for j := range x {
		a := oracle(x[:j+1], nil, o)
		y := append([]float64(nil), x...)
		mask := make([]bool, len(y))
		for k := range mask {
			mask[k] = true
		}
		for k := j + 1; k < len(y); k++ {
			y[k] = 1000 - float64(k)*99
			if (k-j)%2 == 1 {
				mask[k], y[k] = false, math.NaN() // Change future availability as well as values.
			}
		}
		b, e := pivots.Detect(context.Background(), y, mask, o)
		if e != nil {
			t.Fatal(e)
		}
		n := 0
		for n < len(b) && b[n].KnownAt <= int64(j) {
			n++
		}
		mustEvents(t, b[:n], a)
	}
}

// TestPivots_NumericAndWidthBoundaries protects exact comparison semantics,
// maximum representable options and the full-domain validation of short histories.
func TestPivots_NumericAndWidthBoundaries(t *testing.T) {
	zero := math.Copysign(0, -1)
	tiny := math.SmallestNonzeroFloat64
	golden(t, []float64{tiny, zero, tiny}, nil, unit, []pivots.Event{{Kind: pivots.Trough, Index: 1, KnownAt: 2}})
	golden(t, []float64{-tiny, zero, 0, -tiny}, nil, unit, nil)
	golden(t, []float64{1, math.Nextafter(1, 2), 1}, nil, unit,
		[]pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: math.Nextafter(1, 2)}})
	golden(t, []float64{-math.MaxFloat64, math.MaxFloat64, -math.MaxFloat64}, nil, unit,
		[]pivots.Event{{Kind: pivots.Peak, Index: 1, KnownAt: 2, Value: math.MaxFloat64}})
	ctx := context.Background()
	for _, opts := range []pivots.Options{{Left: math.MaxInt - 2, Right: 1}, {Left: 1, Right: math.MaxInt - 2}} {
		golden(t, []float64{1, 3, 1}, nil, opts, nil)
		golden(t, []float64{math.NaN(), math.Inf(1)}, []bool{false, false}, opts, nil)
		result, err := pivots.DetectResult(ctx, []float64{math.Inf(1)}, nil, opts)
		mustErrorIs(t, err, pivots.ErrNonFinite)
		mustNilState(t, result, true, "oversized numeric error")
		s := newStream(t, opts)
		for _, value := range []float64{1, 3, 1} {
			mustEvents(t, push(t, s, value, true), nil)
		}
		checkTail(t, s.Snapshot(), []float64{1, 3, 1}, nil, opts)
	}
	for _, opts := range []pivots.Options{{Left: math.MinInt, Right: 1}, {Left: 1, Right: math.MinInt}, {Left: 1, Right: math.MaxInt}} {
		result, err := pivots.DetectResult(ctx, nil, nil, opts)
		mustErrorIs(t, err, pivots.ErrOption)
		mustNilState(t, result, true, "invalid shoulder")
	}
}

// TestPivots_SentinelAliases verifies each compatibility name by classification,
// rather than matching diagnostics or introducing additional error categories.
func TestPivots_SentinelAliases(t *testing.T) {
	mustErrorIs(t, pivots.ErrInput, pivots.ErrNilContext)
	mustErrorIs(t, pivots.ErrValue, pivots.ErrNonFinite)
	mustErrorIs(t, pivots.ErrLength, pivots.ErrShape)
	// Reversed checks also establish the exact alias identity for callers using either name.
	mustErrorIs(t, pivots.ErrNilContext, pivots.ErrInput)
	mustErrorIs(t, pivots.ErrNonFinite, pivots.ErrValue)
	mustErrorIs(t, pivots.ErrShape, pivots.ErrLength)
}

// TestPivots_IndependentConcurrentInstances exercises independent streams and
// batches over immutable shared inputs; no receiver is concurrently mutated.
func TestPivots_IndependentConcurrentInstances(t *testing.T) {
	const workers = 4
	x, mask := adversarialHistory()
	opts := pivots.Options{Left: 17, Right: 11}
	want := oracle(x, mask, opts)
	reports := make(chan replayReport, workers)
	for i := 0; i < workers; i++ {
		go func() {
			reports <- replayIndependent(context.Background(), x, mask, opts)
		}()
	}
	for i := 0; i < workers; i++ {
		report := <-reports
		if report.err != nil {
			t.Fatal(report.err)
		}
		mustEvents(t, report.batch, want)
		mustEvents(t, report.stream, want)
		checkTail(t, report.state, x, mask, opts)
	}
}
