// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test exercises the public adapters and nilable batch artifact.
// AI-Hints: verify the same scalar mathematics, original slot indices and atomic errors through every facade.

package candleshape_test

import (
	"context"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/market/candleshape"
)

// TestDescribeOHLC_Contract verifies argument ordering, numerical identity and all scalar errors.
// The oracle is independent of both scalar facades, and invalid cases preserve error identity.
func TestDescribeOHLC_Contract(t *testing.T) {
	for _, b := range append(randomBars(1024), candleshape.Bar{}, candleshape.Bar{Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64}) {
		got, err := candleshape.DescribeOHLC(b.Open, b.High, b.Low, b.Close)
		mustErrorIs(t, err, nil)
		mustEqualShape(t, got, ratOracle(b))
		mustEqualShape(t, got, mustDescribe(t, b))
	}
	for _, tc := range []struct {
		b    candleshape.Bar
		want error
	}{
		{candleshape.Bar{Open: math.NaN(), High: -1, Low: 1}, candleshape.ErrValue},
		{candleshape.Bar{Open: 4, High: 3, Low: 0, Close: 1}, candleshape.ErrOHLC},
	} {
		got, err := candleshape.DescribeOHLC(tc.b.Open, tc.b.High, tc.b.Low, tc.b.Close)
		mustErrorIs(t, err, tc.want)
		mustEqualShape(t, got, candleshape.Shape{})
	}
}

// TestSeriesOHLC_ParityAndOwnership stresses mixed exponent scales and masked corrupt payloads.
// Every successful column row is independently checked against the rational oracle or missing state.
func TestSeriesOHLC_ParityAndOwnership(t *testing.T) {
	ctx := context.Background()
	bars := randomBars(1025) // Cross four context checkpoints, not just a small happy path.
	mask := make([]bool, len(bars))
	for i := range bars {
		mask[i] = i%7 != 0
		if !mask[i] {
			bars[i] = candleshape.Bar{Open: math.NaN(), High: math.Inf(-1), Low: math.Inf(1), Close: math.NaN()}
		}
	}
	// Keep a verified flat row and a signed-zero, defined doji inside the admitted grid.
	bars[1] = candleshape.Bar{Open: -7, High: -7, Low: -7, Close: -7}
	bars[2] = candleshape.Bar{Open: math.Copysign(0, -1), High: 1, Low: -1, Close: 0}
	o, h, l, c := priceColumns(bars)
	oldO, oldH, oldL, oldC := priceColumns(bars)
	oldMask := append([]bool(nil), mask...)
	got, err := candleshape.SeriesOHLC(ctx, o, h, l, c, mask)
	mustErrorIs(t, err, nil)
	mustEqualSeries(t, got, mustSeries(t, bars, mask))
	for i, b := range bars {
		want := candleshape.Shape{}
		if mask[i] {
			want = ratOracle(b)
		}
		mustEqualShape(t, got[i], want)
		if mask[i] != oldMask[i] {
			t.Fatalf("mask modified at %d", i)
		}
	}
	mustEqualFloatBits(t, o, oldO)
	mustEqualFloatBits(t, h, oldH)
	mustEqualFloatBits(t, l, oldL)
	mustEqualFloatBits(t, c, oldC)
	// Independently computed artifacts must not share a backing array.
	artifact, err := candleshape.AnalyzeOHLC(ctx, o, h, l, c, mask)
	mustErrorIs(t, err, nil)
	if artifact.IsNil() || artifact.Len() != len(bars) {
		t.Fatalf("artifact=%+v", artifact)
	}
	mustEqualSeries(t, artifact.Shapes, got)
	got[2] = candleshape.Shape{}
	o[2], h[2], l[2], c[2], mask[2] = 7, 7, 7, 7, false
	mustEqualShape(t, artifact.Shapes[2], ratOracle(bars[2]))
}

// TestSeriesOHLC_AdmissionAndErrors tests shape checks before any price access.
// The same malformed input must yield the same sentinel and atomic behavior through AnalyzeOHLC.
func TestSeriesOHLC_AdmissionAndErrors(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, release := context.WithDeadline(ctx, time.Unix(1, 0))
	defer release()
	one, two := []float64{1}, []float64{1, 2}
	bad := []float64{math.NaN()}
	for _, tc := range []struct {
		name       string
		ctx        context.Context
		o, h, l, c []float64
		mask       []bool
		want       error
	}{
		{"nil-context", nil, bad, nil, nil, nil, []bool{}, candleshape.ErrInput},
		{"canceled-context", canceled, bad, nil, nil, nil, []bool{}, context.Canceled},
		{"deadline", expired, nil, nil, nil, nil, nil, context.DeadlineExceeded},
		{"mask-before-columns", ctx, bad, nil, nil, nil, []bool{}, candleshape.ErrShape},
		{"high-short", ctx, one, nil, one, one, nil, candleshape.ErrShape},
		{"low-long", ctx, one, one, two, one, nil, candleshape.ErrShape},
		{"close-short", ctx, one, one, one, nil, nil, candleshape.ErrShape},
		{"empty-open-nonempty-high", ctx, nil, one, nil, nil, nil, candleshape.ErrShape},
		{"mask-does-not-waive-columns", ctx, one, one, nil, one, []bool{false}, candleshape.ErrShape},
		{"value-before-geometry", ctx, bad, []float64{-1}, one, one, nil, candleshape.ErrValue},
		{"first-invalid-index", ctx, []float64{1, 4, math.NaN()}, []float64{1, 3, 0}, []float64{1, 0, 0}, []float64{1, 2, 0}, nil, candleshape.ErrOHLC},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := candleshape.SeriesOHLC(tc.ctx, tc.o, tc.h, tc.l, tc.c, tc.mask)
			mustErrorIs(t, err, tc.want)
			if got != nil {
				t.Fatalf("partial slice=%+v", got)
			}
			res, err := candleshape.AnalyzeOHLC(tc.ctx, tc.o, tc.h, tc.l, tc.c, tc.mask)
			mustErrorIs(t, err, tc.want)
			if !res.IsNil() {
				t.Fatalf("partial artifact=%+v", res)
			}
			if tc.name == "first-invalid-index" {
				// Error strings are checked only for the promised diagnostic after errors.Is.
				if want := fmt.Sprintf("candleshape: bar[1]: %v", candleshape.ErrOHLC); err.Error() != want {
					t.Fatalf("diagnostic=%q want=%q", err, want)
				}
			}
		})
	}
}

// TestSeriesOHLC_EmptyAndAliasedColumns verifies non-nil empty success and read-only aliases.
// A price column may be shared by all OHLC fields, but mismatched lengths remain errors.
func TestSeriesOHLC_EmptyAndAliasedColumns(t *testing.T) {
	ctx := context.Background()
	for bits := 0; bits < 32; bits++ {
		var columns [4][]float64
		for i := range columns {
			if bits&(1<<i) != 0 {
				columns[i] = []float64{}
			}
		}
		var mask []bool
		if bits&16 != 0 {
			mask = []bool{}
		}
		got, err := candleshape.SeriesOHLC(ctx, columns[0], columns[1], columns[2], columns[3], mask)
		mustErrorIs(t, err, nil)
		mustEqualSeries(t, got, []candleshape.Shape{})
		res, err := candleshape.AnalyzeOHLC(ctx, columns[0], columns[1], columns[2], columns[3], mask)
		mustErrorIs(t, err, nil)
		if res.IsNil() || res.Len() != 0 || res.Shapes == nil {
			t.Fatalf("empty artifact=%+v", res)
		}
	}
	prices := []float64{0, -1, math.MaxFloat64, math.SmallestNonzeroFloat64, math.NaN()}
	got, err := candleshape.SeriesOHLC(ctx, prices, prices, prices, prices, []bool{true, true, true, true, false})
	mustErrorIs(t, err, nil)
	mustEqualSeries(t, got, []candleshape.Shape{{Valid: true}, {Valid: true}, {Valid: true}, {Valid: true}, {}})
}

// TestSeriesOHLC_CancellationAndChunking checks the shared checkpoint and original-grid laws.
// The deterministic context cancels at admission, a masked stride, or final publication.
func TestSeriesOHLC_CancellationAndChunking(t *testing.T) {
	for _, tc := range []struct{ n, at int }{{0, 1}, {0, 2}, {255, 2}, {256, 2}, {257, 2}, {513, 3}, {513, 4}} {
		prices := make([]float64, tc.n)
		mask := make([]bool, tc.n)
		ctx := newPollContext(tc.at)
		res, err := candleshape.AnalyzeOHLC(ctx, prices, prices, prices, prices, mask)
		ctx.cancel()
		mustErrorIs(t, err, context.Canceled)
		if !res.IsNil() || ctx.calls != tc.at {
			t.Fatalf("n=%d at=%d calls=%d partial=%t", tc.n, tc.at, ctx.calls, !res.IsNil())
		}
	}
	ctx := context.Background()
	bars := randomBars(24)
	o, h, l, c := priceColumns(bars)
	mask := make([]bool, len(bars))
	for i := range mask {
		mask[i] = i%3 != 0
	}
	whole, err := candleshape.SeriesOHLC(ctx, o, h, l, c, mask)
	mustErrorIs(t, err, nil)
	for split := 0; split <= len(bars); split++ {
		a, err := candleshape.SeriesOHLC(ctx, o[:split], h[:split], l[:split], c[:split], mask[:split])
		mustErrorIs(t, err, nil)
		b, err := candleshape.SeriesOHLC(ctx, o[split:], h[split:], l[split:], c[split:], mask[split:])
		mustErrorIs(t, err, nil)
		mustEqualSeries(t, append(a, b...), whole)
	}
}

// TestAnalyze_ParityAndAtomicity checks that the result facade does not add a numerical mode.
// It preserves empty, masked, flat, measurable and every canonical failure state.
func TestAnalyze_ParityAndAtomicity(t *testing.T) {
	ctx := context.Background()
	bars := []candleshape.Bar{{}, {Open: 10, High: 15, Low: 5, Close: 12}, {Open: math.NaN()}}
	for _, tc := range []struct {
		bars []candleshape.Bar
		mask []bool
	}{{nil, nil}, {[]candleshape.Bar{}, []bool{}}, {bars, []bool{true, true, false}}, {bars, []bool{false, false, false}}, {bars[:2], nil}} {
		got, err := candleshape.Analyze(ctx, tc.bars, tc.mask)
		mustErrorIs(t, err, nil)
		if got.IsNil() || got.Len() != len(tc.bars) {
			t.Fatalf("artifact=%+v", got)
		}
		mustEqualSeries(t, got.Shapes, mustSeries(t, tc.bars, tc.mask))
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		ctx  context.Context
		bars []candleshape.Bar
		mask []bool
		want error
	}{{nil, bars, nil, candleshape.ErrInput}, {cancelCtx, bars, []bool{}, context.Canceled}, {ctx, bars, []bool{}, candleshape.ErrShape}, {ctx, bars, nil, candleshape.ErrValue}, {ctx, []candleshape.Bar{{High: -1}}, nil, candleshape.ErrOHLC}} {
		res, err := candleshape.Analyze(tc.ctx, tc.bars, tc.mask)
		mustErrorIs(t, err, tc.want)
		if !res.IsNil() {
			t.Fatalf("partial artifact=%+v", res)
		}
	}
}

// TestResult_NilabilityAndQueries anchors the structural core.Nilable method contract.
// No dependency on graph storage is needed to check the exact interface method set.
func TestResult_NilabilityAndQueries(t *testing.T) {
	var absent *candleshape.Result
	var nilable interface{ IsNil() bool } = absent
	if !nilable.IsNil() || absent.Len() != 0 || absent.Clone() != nil {
		t.Fatal("typed-nil result contract failed")
	}
	got, err := absent.At(-1)
	mustErrorIs(t, err, candleshape.ErrNilResult)
	mustEqualShape(t, got, candleshape.Shape{})
	zero := &candleshape.Result{}
	nilable = zero
	if nilable.IsNil() || zero.Len() != 0 || zero.Clone().Shapes != nil {
		t.Fatal("zero result must be non-nil with nil Shapes")
	}
	empty, err := candleshape.Analyze(context.Background(), nil, nil)
	mustErrorIs(t, err, nil)
	if empty.IsNil() || empty.Clone().Shapes == nil {
		t.Fatal("successful empty artifact lost non-nil slice")
	}
	for _, r := range []*candleshape.Result{zero, empty} {
		got, err := r.At(0)
		mustErrorIs(t, err, candleshape.ErrIndex)
		mustEqualShape(t, got, candleshape.Shape{})
	}
	res := &candleshape.Result{Shapes: []candleshape.Shape{{}, {Valid: true}, shape(.2, .3, .5, candleshape.DirectionUp)}}
	if res.Len() != 3 || res.IsNil() {
		t.Fatal("slot count must include missing and flat rows")
	}
	for i, want := range res.Shapes {
		got, err := res.At(i)
		mustErrorIs(t, err, nil)
		mustEqualShape(t, got, want)
	}
	for _, i := range []int{-1, 3, int(^uint(0) >> 1)} {
		got, err := res.At(i)
		mustErrorIs(t, err, candleshape.ErrIndex)
		mustEqualShape(t, got, candleshape.Shape{})
	}
	// At returns a value copy, not an alias to a mutable row.
	row, err := res.At(2)
	mustErrorIs(t, err, nil)
	row.Body = 1
	if res.Shapes[2].Body == row.Body {
		t.Fatal("At returned an alias")
	}
}

// TestResult_CloneDetachesCurrentValues checks ownership and no silent revalidation.
// A caller-edited artifact is copied bit-for-bit, even when no longer a valid kernel output.
func TestResult_CloneDetachesCurrentValues(t *testing.T) {
	original := &candleshape.Result{Shapes: []candleshape.Shape{{Body: math.Copysign(0, -1)}, {Upper: math.Float64frombits(0x7ff8000000000123)}, shape(.2, .3, .5, -1)}}
	clone := original.Clone()
	if clone == original || clone.IsNil() {
		t.Fatal("clone must have its own header")
	}
	mustEqualSeries(t, clone.Shapes, original.Shapes)
	original.Shapes[0].Body = 1
	clone.Shapes[2].Direction = 0
	if !math.Signbit(clone.Shapes[0].Body) || original.Shapes[2].Direction != -1 {
		t.Fatal("clone must not share row storage")
	}
	view := &candleshape.Result{Shapes: original.Shapes[:0]}
	copyView := view.Clone()
	if copyView.Shapes == nil || cap(copyView.Shapes) != 0 || copyView.Len() != 0 {
		t.Fatal("empty clone must not retain the source backing capacity")
	}
}

// TestFacades_AllocationBudget protects the scalar and column hot paths.
// Result headers are measured separately from the one detached slice allocation.
func TestFacades_AllocationBudget(t *testing.T) {
	ctx := context.Background()
	bars := []candleshape.Bar{{Open: 100, High: 104, Low: 96, Close: 101}, {Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64}}
	o, h, l, c := priceColumns(bars)
	for _, b := range bars {
		if n := testing.AllocsPerRun(100, func() {
			_, err := candleshape.DescribeOHLC(b.Open, b.High, b.Low, b.Close)
			if err != nil {
				t.Fatal(err)
			}
		}); n != 0 {
			t.Fatalf("DescribeOHLC allocs=%g", n)
		}
	}
	if n := testing.AllocsPerRun(100, func() {
		got, err := candleshape.SeriesOHLC(ctx, o, h, l, c, nil)
		if err != nil || len(got) != len(bars) {
			t.Fatalf("len=%d err=%v", len(got), err)
		}
	}); n != 1 {
		t.Fatalf("SeriesOHLC allocs=%g want=1", n)
	}
}

// TestAnalyze_CancellationAfterAdmission protects atomic object publication at later checkpoints.
// A complete prefix or a fully masked batch must never escape through the Result wrapper.
func TestAnalyze_CancellationAfterAdmission(t *testing.T) {
	for _, tc := range []struct {
		n, at  int
		masked bool
	}{{0, 2, false}, {257, 2, true}, {513, 3, true}, {513, 4, false}} {
		bars := make([]candleshape.Bar, tc.n)
		var valid []bool
		if tc.masked {
			valid = make([]bool, tc.n)
		}
		ctx := newPollContext(tc.at)
		res, err := candleshape.Analyze(ctx, bars, valid)
		ctx.cancel()
		mustErrorIs(t, err, context.Canceled)
		if !res.IsNil() || ctx.calls != tc.at {
			t.Fatalf("n=%d at=%d calls=%d partial=%t", tc.n, tc.at, ctx.calls, !res.IsNil())
		}
	}
}

// TestAnalyzeOHLC_ConcurrentReadOnlyQueries verifies independent artifacts and shared read-only inputs.
// Workers mutate only their own cloned artifacts; the test owner checks every returned row.
func TestAnalyzeOHLC_ConcurrentReadOnlyQueries(t *testing.T) {
	const workers = 8
	bars := randomBars(32)
	o, h, l, c := priceColumns(bars)
	ctx := context.Background()
	shared, err := candleshape.AnalyzeOHLC(ctx, o, h, l, c, nil)
	mustErrorIs(t, err, nil)
	want := mustSeries(t, bars, nil)
	type outcome struct {
		result *candleshape.Result
		err    error
	}
	results := make(chan outcome, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			independent, err := candleshape.AnalyzeOHLC(ctx, o, h, l, c, nil)
			if err != nil {
				results <- outcome{err: err}
				return
			}
			clone := shared.Clone() // All workers read the same immutable source result.
			row, err := clone.At(0)
			if err != nil {
				results <- outcome{err: err}
				return
			}
			clone.Shapes[0] = candleshape.Shape{} // No worker mutates the shared artifact.
			independent.Shapes[0] = row
			results <- outcome{result: independent}
		}()
	}
	wg.Wait() // The owning goroutine performs assertions after all workers finish.
	for i := 0; i < workers; i++ {
		got := <-results
		mustErrorIs(t, got.err, nil)
		if got.result.IsNil() {
			t.Fatal("worker returned nil result")
		}
		mustEqualSeries(t, got.result.Shapes, want)
	}
	mustEqualSeries(t, shared.Shapes, want)
}
