// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test protects the public admission, numerical and causal contracts.
// This file covers the normative scalar and row-oriented surfaces without accessing private kernels.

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

// TestDescribe_GoldenBullish anchors the exact bullish proportions against the normative rational example.
// Checks that movement is classified from Close > Open, not from the size of a shadow.
func TestDescribe_GoldenBullish(t *testing.T) {
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: 10, High: 15, Low: 5, Close: 12}), shape(.2, .3, .5, 1))
}

// TestDescribe_GoldenBearish checks that swapping temporal body endpoints preserves all three fractions.
// The sign of movement changes, but the physical candle geometry does not.
func TestDescribe_GoldenBearish(t *testing.T) {
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: 12, High: 15, Low: 5, Close: 10}), shape(.2, .3, .5, -1))
}

// TestDescribe_GoldenDoji distinguishes equal open and close from an undefined price range.
// A zero body can coexist with a measurable range and two equal shadows.
func TestDescribe_GoldenDoji(t *testing.T) {
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: 10, High: 15, Low: 5, Close: 10}), shape(0, .5, .5, 0))
}

// TestDescribe_FlatCandle exercises flat observations across the finite price domain.
// The exact zero range is admitted with Valid=true, not treated as a division error.
func TestDescribe_FlatCandle(t *testing.T) {
	for _, v := range []float64{7, -7, 0, math.MaxFloat64, -math.MaxFloat64, math.SmallestNonzeroFloat64} {
		mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: v, High: v, Low: v, Close: v}), candleshape.Shape{Valid: true})
	}
}

// TestDescribe_OppositeExtremeMaxFloat protects the opposite-extreme denominator and full-range body.
// These finite endpoints cannot safely be subtracted using only float64 arithmetic.
func TestDescribe_OppositeExtremeMaxFloat(t *testing.T) {
	m := math.MaxFloat64
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: 0, High: m, Low: -m, Close: m}), shape(.5, 0, .5, 1))
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: m, High: m, Low: -m, Close: -m}), shape(1, 0, 0, -1))
}

// TestDescribe_SubnormalPrices checks proportions of neighboring minimum-subnormal prices.
// An exact common-unit integer ratio of one third must not lose small endpoints.
func TestDescribe_SubnormalPrices(t *testing.T) {
	u := math.SmallestNonzeroFloat64
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: u, High: 3 * u, Low: 0, Close: 2 * u}), shape(1.0/3, 1.0/3, 1.0/3, 1))
}

// TestDescribe_SubULPBodyDirection requires direction to survive a ratio rounded to zero.
// Both upward and downward movements must retain their original comparison sign.
func TestDescribe_SubULPBodyDirection(t *testing.T) {
	m, u := math.MaxFloat64, math.SmallestNonzeroFloat64
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: 0, High: m, Low: -m, Close: u}), shape(0, .5, .5, 1))
	mustEqualShape(t, mustDescribe(t, candleshape.Bar{Open: u, High: m, Low: -m, Close: 0}), shape(0, .5, .5, -1))
}

// TestDescribe_SignedZero checks every published numerical zero against the rational reference.
// Mixed signed input zeros are admitted without publishing negative zero.
func TestDescribe_SignedZero(t *testing.T) {
	neg := math.Copysign(0, -1)
	for _, b := range []candleshape.Bar{
		{Open: neg, High: 0, Low: neg, Close: 0},
		{Open: 0, High: neg, Low: 0, Close: neg},
		{Open: neg, High: 1, Low: 0, Close: 0},
		{Open: 0, High: neg, Low: -1, Close: neg},
		{Open: neg, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: 0},
	} {
		mustEqualShape(t, mustDescribe(t, b), ratOracle(b))
	}
}

// TestDescribe_LargeBaseSpread defends nearby large prices and entirely negative ranges.
// The small real spread between adjacent representable endpoints must survive normalization.
func TestDescribe_LargeBaseSpread(t *testing.T) {
	base := 1e16
	next := math.Nextafter(base, math.Inf(1))
	b := candleshape.Bar{Open: base, High: base + 8, Low: base - 2, Close: next}
	mustEqualShape(t, mustDescribe(t, b), shape(.2, .6, .2, 1))
	b = candleshape.Bar{Open: base, High: math.Nextafter(next, math.Inf(1)), Low: 1, Close: next}
	mustEqualShape(t, mustDescribe(t, b), ratOracle(b))
	// Entirely negative range and a wide same-sign difference that needs exact subtraction.
	b = candleshape.Bar{Open: -base, High: -1, Low: -base - 8, Close: -next}
	mustEqualShape(t, mustDescribe(t, b), ratOracle(b))
}

// TestDescribe_RoundingBoundaries anchors halfway rounding and the gradual-underflow boundary.
// The expected body values are explicit binary64 midpoint witnesses, checked against an independent oracle.
func TestDescribe_RoundingBoundaries(t *testing.T) {
	// Establish the final-grid unit and the first normal number before constructing exact ties.
	u := math.SmallestNonzeroFloat64
	minNormal := math.Ldexp(1, -1022)
	halfULP := math.Ldexp(1, -53)
	cases := []struct {
		name string
		b    candleshape.Bar
		body float64
	}{
		{"normal-even-down", candleshape.Bar{Open: -1, High: 1, Low: -1, Close: halfULP}, .5},
		{"normal-even-up", candleshape.Bar{Open: -1, High: 1, Low: -1, Close: 3 * halfULP}, .5 + 2*halfULP},
		{"normal-carry", candleshape.Bar{Open: -1, High: 1, Low: -1, Close: math.Nextafter(1, 0)}, 1},
		{"zero-tie", candleshape.Bar{Open: 0, High: 2, Low: 0, Close: u}, 0},
		{"above-zero-tie", candleshape.Bar{Open: 0, High: 1.5, Low: 0, Close: u}, u},
		{"below-zero-tie", candleshape.Bar{Open: 0, High: 3, Low: 0, Close: u}, 0},
		{"deep-underflow", candleshape.Bar{Open: 0, High: 4, Low: 0, Close: u}, 0},
		{"subnormal-even-up", candleshape.Bar{Open: 0, High: 2, Low: 0, Close: 3 * u}, 2 * u},
		{"subnormal-even-down", candleshape.Bar{Open: 0, High: 2, Low: 0, Close: 5 * u}, 2 * u},
		{"subnormal-exact", candleshape.Bar{Open: 0, High: 2, Low: 0, Close: 2 * u}, u},
		{"normal-boundary", candleshape.Bar{Open: 0, High: 2, Low: 0, Close: 2*minNormal - u}, minNormal},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := mustDescribe(t, tc.b)
			mustEqualShape(t, got, ratOracle(tc.b))
			if math.Float64bits(got.Body) != math.Float64bits(tc.body) || got.Direction != 1 {
				t.Fatalf("Body=%x Direction=%d, want %x +1", math.Float64bits(got.Body), got.Direction, math.Float64bits(tc.body))
			}
		})
	}
}

// TestDescribe_Errors tests every nonfinite OHLC field and each geometric inequality.
// Nonfinite admission must take precedence over an otherwise invalid finite geometry.
func TestDescribe_Errors(t *testing.T) {
	// Keep geometry invalid too, so the test proves numeric admission priority.
	for _, value := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		for field := 0; field < 4; field++ {
			prices := [4]float64{10, 5, 15, 12} // Deliberately invalid geometry too.
			prices[field] = value
			got, err := candleshape.Describe(candleshape.Bar{Open: prices[0], High: prices[1], Low: prices[2], Close: prices[3]})
			mustErrorIs(t, err, candleshape.ErrValue)
			mustEqualShape(t, got, candleshape.Shape{})
		}
	}
	for _, b := range []candleshape.Bar{
		{Open: 4, High: 15, Low: 5, Close: 12},
		{Open: 16, High: 15, Low: 5, Close: 12},
		{Open: 10, High: 15, Low: 5, Close: 4},
		{Open: 10, High: 15, Low: 5, Close: 16},
		{Open: 10, High: 5, Low: 15, Close: 12},
		{Open: 7, High: 7, Low: 7, Close: 8},
	} {
		got, err := candleshape.Describe(b)
		mustErrorIs(t, err, candleshape.ErrOHLC)
		mustEqualShape(t, got, candleshape.Shape{})
	}
}

// TestSeries_MaskSkipIntegrity checks masked corrupt rows, a flat bar and both directions.
// The source index grid is preserved even when every observation is unavailable.
func TestSeries_MaskSkipIntegrity(t *testing.T) {
	bars := []candleshape.Bar{
		{Open: 10, High: 15, Low: 5, Close: 12},
		{Open: math.NaN(), High: math.Inf(1), Low: math.Inf(-1)},
		{Open: 7, High: 7, Low: 7, Close: 7},
		{Open: 10, High: 5, Low: 15, Close: 12},
		{Open: 12, High: 15, Low: 5, Close: 10},
	}
	mask := []bool{true, false, true, false, true}
	want := []candleshape.Shape{shape(.2, .3, .5, 1), {}, {Valid: true}, {}, shape(.2, .3, .5, -1)}
	mustEqualSeries(t, mustSeries(t, bars, mask), want)
	mask = []bool{false, false, false, false, false}
	mustEqualSeries(t, mustSeries(t, bars, mask), make([]candleshape.Shape, len(bars)))
}

// TestSeries_ShapeAndContextErrors verifies admission precedence and indexed error identity.
// Failures never publish a partial slice, even if earlier rows were valid.
func TestSeries_ShapeAndContextErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, release := context.WithDeadline(context.Background(), time.Unix(1, 0))
	defer release()
	bars := []candleshape.Bar{{}, {Open: 2, High: 1, Low: 3, Close: 2}, {Open: math.NaN()}}
	cases := []struct {
		name string
		ctx  context.Context
		bars []candleshape.Bar
		mask []bool
		want error
	}{
		{"nil-first", nil, bars, []bool{}, candleshape.ErrInput},
		{"cancel-first", ctx, bars, []bool{}, context.Canceled},
		{"deadline-first", deadline, nil, nil, context.DeadlineExceeded},
		{"shape-first", context.Background(), bars, []bool{}, candleshape.ErrShape},
		{"empty-mask-mismatch", context.Background(), nil, []bool{false}, candleshape.ErrShape},
		{"first-row-domain", context.Background(), bars, nil, candleshape.ErrOHLC},
		{"next-row-value", context.Background(), bars, []bool{true, false, true}, candleshape.ErrValue},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := candleshape.Series(tc.ctx, tc.bars, tc.mask)
			mustErrorIs(t, err, tc.want)
			if got != nil {
				t.Fatalf("partial result: %+v", got)
			}
		})
	}
	_, err := candleshape.Series(context.Background(), bars, nil)
	mustErrorIs(t, err, candleshape.ErrOHLC)
	// Error text is checked only as a diagnostic after sentinel classification.
	if want := fmt.Sprintf("candleshape: bar[1]: %v", candleshape.ErrOHLC); err.Error() != want {
		t.Fatalf("diagnostic=%q want %q", err, want)
	}
}

// TestSeries_EmptyInput distinguishes nil and empty inputs from failure.
// All compatible zero-length input and mask combinations return non-nil empty output.
func TestSeries_EmptyInput(t *testing.T) {
	for _, bars := range [][]candleshape.Bar{nil, {}} {
		for _, mask := range [][]bool{nil, {}} {
			got := mustSeries(t, bars, mask)
			if got == nil || len(got) != 0 {
				t.Fatalf("empty output = %#v", got)
			}
		}
	}
}

// TestSeries_CancellationCheckpoints uses logical cancellation rather than wall-clock timeouts.
// All-masked batches still poll at the same stride and before publication.
func TestSeries_CancellationCheckpoints(t *testing.T) {
	for _, tc := range []struct {
		n, at  int
		masked bool
	}{
		{0, 2, false}, {1, 2, false}, {256, 2, true}, {257, 2, true}, {513, 3, true}, {513, 4, false},
	} {
		bars := make([]candleshape.Bar, tc.n)
		var mask []bool
		if tc.masked {
			mask = make([]bool, tc.n)
		}
		ctx := newPollContext(tc.at)
		got, err := candleshape.Series(ctx, bars, mask)
		ctx.cancel()
		mustErrorIs(t, err, context.Canceled)
		if got != nil || ctx.calls != tc.at {
			t.Fatalf("n=%d at=%d calls=%d partial=%t", tc.n, tc.at, ctx.calls, got != nil)
		}
	}
	// Check the exact successful checkpoint count on a fully masked multi-stride series.
	ctx := newPollContext(99)
	defer ctx.cancel()
	got, err := candleshape.Series(ctx, make([]candleshape.Bar, 513), make([]bool, 513))
	if err != nil || len(got) != 513 || ctx.calls != 4 {
		t.Fatalf("polling: len=%d calls=%d err=%v", len(got), ctx.calls, err)
	}
}

// TestSeries_ChunkPrefixAndOwnership checks every possible partition and suffix replacement.
// The result must not alias or modify the source bars, mask, or another result.
func TestSeries_ChunkPrefixAndOwnership(t *testing.T) {
	bars := randomBars(40)
	mask := make([]bool, len(bars))
	for i := range mask {
		mask[i] = i%5 != 0
	}
	bars[0].Open = math.NaN()
	before := append([]candleshape.Bar(nil), bars...)
	beforeMask := append([]bool(nil), mask...)
	whole := mustSeries(t, bars, mask)
	for i := range bars {
		if mask[i] {
			mustEqualShape(t, whole[i], mustDescribe(t, bars[i]))
		} else {
			mustEqualShape(t, whole[i], candleshape.Shape{})
		}
	}
	// Every partition must preserve the full output; changing later admitted values must not rewrite the prefix.
	for split := 0; split <= len(bars); split++ {
		left := mustSeries(t, bars[:split], mask[:split])
		right := mustSeries(t, bars[split:], mask[split:])
		mustEqualSeries(t, append(left, right...), whole)
		changed := append([]candleshape.Bar(nil), bars...)
		for i := split; i < len(changed); i++ {
			changed[i] = candleshape.Bar{Open: 1, High: 5, Low: -3, Close: 2}
		}
		mustEqualSeries(t, mustSeries(t, changed, mask)[:split], whole[:split])
	}
	// Compare raw price bits because NaN is not equal to itself and signed zeros compare equal.
	for i, b := range bars {
		old := before[i]
		if math.Float64bits(b.Open) != math.Float64bits(old.Open) || math.Float64bits(b.High) != math.Float64bits(old.High) || math.Float64bits(b.Low) != math.Float64bits(old.Low) || math.Float64bits(b.Close) != math.Float64bits(old.Close) || mask[i] != beforeMask[i] {
			t.Fatalf("mutated input %d", i)
		}
	}
	other := mustSeries(t, bars, mask)
	whole[1] = candleshape.Shape{}
	mustEqualShape(t, other[1], mustDescribe(t, bars[1]))
	bars[1] = candleshape.Bar{}
	if !other[1].Defined {
		t.Fatal("output must remain detached")
	}
}

// TestSeries_ConcurrentIndependentCalls exercises simultaneous read-only batch calls.
// Each worker publishes an independent result; assertions run in the owning test goroutine.
func TestSeries_ConcurrentIndependentCalls(t *testing.T) {
	bars := randomBars(32)
	want := mustSeries(t, bars, nil)
	const workers = 8
	var wg sync.WaitGroup
	results := make(chan []candleshape.Shape, workers)
	errs := make(chan error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := candleshape.Series(context.Background(), bars, nil)
			results <- got
			errs <- err
		}()
	}
	wg.Wait() // Join before evaluating results in the owner goroutine.
	for i := 0; i < workers; i++ {
		mustErrorIs(t, <-errs, nil)
		mustEqualSeries(t, <-results, want)
	}
}

// TestDescribe_ZeroAllocations measures scalar and batch allocations on both numerical paths.
// The scalar contract is zero heap allocations; a nonempty batch owns exactly one output slice.
func TestDescribe_ZeroAllocations(t *testing.T) {
	bars := []candleshape.Bar{
		{Open: 100, High: 104, Low: 96, Close: 101},
		{Open: 0, High: math.MaxFloat64, Low: -math.MaxFloat64, Close: math.SmallestNonzeroFloat64},
		{Open: -1, High: 1, Low: -1, Close: math.Ldexp(1, -53)},
		{},
	}
	for _, b := range bars {
		if n := testing.AllocsPerRun(100, func() {
			_, err := candleshape.Describe(b)
			if err != nil {
				t.Fatal(err)
			}
		}); n != 0 {
			t.Fatalf("Describe(%+v) allocs=%g", b, n)
		}
	}
	ctx := context.Background()
	if n := testing.AllocsPerRun(100, func() {
		got, err := candleshape.Series(ctx, bars, nil)
		if err != nil || len(got) != len(bars) {
			t.Fatal(err)
		}
	}); n != 1 {
		t.Fatalf("Series allocs=%g want 1", n)
	}
}
