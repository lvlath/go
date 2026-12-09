// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test anchors the public numerical and lifecycle contracts.
// The suite uses external calls, exact masks and deterministic fixtures.
package bbands_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/indicators/bbands"
)

// TestBBands_PopulationGolden checks the population estimator against a hand-derived three-point window.
// The warmup prefix is explicitly missing rather than a zero-valued measurement.
func TestBBands_PopulationGolden(t *testing.T) {
	r := compute(t, []float64{1, 2, 3}, bbands.Options{Period: 3, Multiplier: 2})
	for i := 0; i < 2; i++ {
		assertRow(t, r, i, [5]float64{}, [3]bool{}, 0)
	}
	s := math.Sqrt(2.0 / 3)
	assertRow(t, r, 2, [5]float64{2, 2 + 2*s, 2 - 2*s, 0.8061862178478972, 1.632993161855452}, [3]bool{true, true, true}, 32)
}

// TestBBands_SampleGolden checks the P-1 estimator with exactly representable channels.
// This fixture also protects the valid zero lower band.
func TestBBands_SampleGolden(t *testing.T) {
	r := compute(t, []float64{1, 2, 3}, bbands.Options{Period: 3, DDOF: 1, Multiplier: 2})
	assertRow(t, r, 2, [5]float64{2, 4, 0, 0.75, 2}, [3]bool{true, true, true}, 0)
}

// TestBBands_ConstantZeroSigma checks positive, negative and signed-zero constant histories.
// Even MaxFloat64 and a huge multiplier must not manufacture overflow when Q=0.
func TestBBands_ConstantZeroSigma(t *testing.T) {
	for _, v := range []float64{5, -5, 0, math.Copysign(0, -1), math.MaxFloat64} {
		r := compute(t, []float64{v, v, v, v}, bbands.Options{Period: 3, Multiplier: math.MaxFloat64})
		want := v
		if want == 0 {
			want = 0
		}
		for i := 2; i < 4; i++ {
			assertRow(t, r, i, [5]float64{want, want, want, 0, 0}, [3]bool{true, false, v > 0}, 0)
		}
	}
}

// TestBBands_ZeroNegativeMean separates signed-center readiness from nonzero dispersion.
// A last observation at the exact center independently anchors PercentB=1/2.
func TestBBands_ZeroNegativeMean(t *testing.T) {
	for _, shift := range []float64{0, -2} {
		r := compute(t, []float64{shift - 1, shift, shift + 1}, bbands.Options{Period: 3, Multiplier: 2})
		s := math.Sqrt(2.0 / 3)
		assertRow(t, r, 2, [5]float64{shift, shift + 2*s, shift - 2*s, 0.8061862178478972, 0}, [3]bool{true, true, false}, 32)
	}
	// A current observation equal to the center really does have PercentB=0.5.
	r := compute(t, []float64{-1, 1, 0}, bbands.Options{Period: 3, Multiplier: 2})
	assertBits(t, r.PercentB[2], 0.5, "current equals center")
}

// TestBBands_PeriodOne checks the smallest admissible population window.
// A single observation has zero dispersion and a width mask controlled by its sign.
func TestBBands_PeriodOne(t *testing.T) {
	r := compute(t, []float64{2, -3, 0, math.SmallestNonzeroFloat64}, bbands.Options{Period: 1, Multiplier: 2})
	for i, v := range []float64{2, -3, 0, math.SmallestNonzeroFloat64} {
		assertRow(t, r, i, [5]float64{v, v, v, 0, 0}, [3]bool{true, false, v > 0}, 0)
	}
}

// TestBBands_LargeExactOffset protects a small dispersion on a 10^16 origin.
// Ratios must not lose the centered residual because the prices are large.
func TestBBands_LargeExactOffset(t *testing.T) {
	r := compute(t, []float64{1e16, 1e16 + 2, 1e16 + 4}, bbands.Options{Period: 3, Multiplier: 2})
	assertBits(t, r.Middle[2], 1e16+2, "mean")
	assertULP(t, r.PercentB[2], 0.8061862178478972, 32, "offset ratio")
	assertULP(t, r.Bandwidth[2], 4*math.Sqrt(8.0/3)/(1e16+2), 32, "offset BW")
}

// TestBBands_RoundedBandsEqual anchors the case in which all displayed bands coincide.
// The exact width still defines both derivatives and a position above one.
func TestBBands_RoundedBandsEqual(t *testing.T) {
	r := compute(t, []float64{1e16, 1e16, 1e16 + 2}, bbands.Options{Period: 3, Multiplier: 0.1})
	assertRow(t, r, 2, [5]float64{1e16, 1e16, 1e16, 7.571067811865475, 1.885618083164127e-17}, [3]bool{true, true, true}, 32)
}

// TestBBands_OptionsErrors checks all invalid policy fields before empty-history success.
// Classification uses sentinel identity rather than formatted field diagnostics.
func TestBBands_OptionsErrors(t *testing.T) {
	bad := []bbands.Options{
		{}, {Period: -1, Multiplier: 2}, {Period: 1, DDOF: 1, Multiplier: 2}, {Period: 3, DDOF: 2, Multiplier: 2}, {Period: 3, DDOF: -1, Multiplier: 2},
		{Period: 3, Multiplier: 0}, {Period: 3, Multiplier: -1}, {Period: 3, Multiplier: math.NaN()}, {Period: 3, Multiplier: math.Inf(1)}, {Period: 3, Multiplier: math.Inf(-1)},
	}
	for i, o := range bad {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			r, err := bbands.Compute(context.Background(), nil, o)
			mustNilState(t, r, true, "invalid option")
			mustErrorIs(t, err, bbands.ErrInvalidOption)
		})
	}
}

// TestBBands_PrecedenceAndWarmup checks context, option, full-history and warmup precedence.
// An oversized period must neither allocate proportionally to P nor skip input validation.
func TestBBands_PrecedenceAndWarmup(t *testing.T) {
	ctx := context.Background()
	opts := bbands.Options{Period: math.MaxInt, Multiplier: 2}
	for _, x := range [][]float64{nil, {}, {1, -1, 0}} {
		r := compute(t, x, opts)
		for i := range x {
			assertRow(t, r, i, [5]float64{}, [3]bool{}, 0)
		}
	}
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		r, err := bbands.Compute(ctx, []float64{1, v}, opts)
		mustNilState(t, r, true, "nonfinite warmup")
		mustErrorIs(t, err, bbands.ErrNonFinite)
	}
	// Whole-history validation precedes an overflowing first window.
	r, err := bbands.Compute(ctx, []float64{math.MaxFloat64, -math.MaxFloat64, math.NaN()}, bbands.Options{Period: 2, Multiplier: 2})
	mustNilState(t, r, true, "whole validation")
	mustErrorIs(t, err, bbands.ErrNonFinite)
	r, err = bbands.Compute(nil, []float64{math.NaN()}, bbands.Options{})
	mustNilState(t, r, true, "nil context")
	mustErrorIs(t, err, bbands.ErrNilContext)
	c, cancel := context.WithCancel(ctx)
	cancel()
	r, err = bbands.Compute(c, nil, bbands.Options{})
	mustNilState(t, r, true, "canceled context")
	mustErrorIs(t, err, context.Canceled)
	deadline, stop := context.WithDeadline(ctx, time.Unix(1, 0))
	defer stop()
	r, err = bbands.Compute(deadline, nil, opts)
	mustNilState(t, r, true, "deadline")
	mustErrorIs(t, err, context.DeadlineExceeded)
}

// TestBBands_UnclampedAndEviction checks signed excursions, exact boundary touches and eviction.
// A departed outlier cannot leave residual dispersion in a newly constant window.
func TestBBands_UnclampedAndEviction(t *testing.T) {
	x := []float64{100, 100, 100, 130, 100, 100, 100, 70, 100, 100, 100}
	r := compute(t, x, bbands.Options{Period: 3, Multiplier: 1})
	if r.PercentB[3] <= 1 || r.PercentB[7] >= 0 {
		t.Fatalf("clamped breakout: %g %g", r.PercentB[3], r.PercentB[7])
	}
	for _, i := range []int{2, 6, 10} {
		assertRow(t, r, i, [5]float64{100, 100, 100, 0, 0}, [3]bool{true, false, true}, 0)
	}
	// Zero and one are valid exact boundary positions, not masks.
	r = compute(t, []float64{3, 1, 3}, bbands.Options{Period: 2, Multiplier: 1})
	assertRow(t, r, 1, [5]float64{2, 3, 1, 0, 1}, [3]bool{true, true, true}, 0)
	assertRow(t, r, 2, [5]float64{2, 3, 1, 1, 1}, [3]bool{true, true, true}, 0)
}

// TestBBands_ExtendedRange checks underflow and overflow of intermediate quantities.
// Readiness follows exact dispersion and center sign, not rounded intermediates.
func TestBBands_ExtendedRange(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	maxN := math.MaxFloat64
	t.Run("subnormal mean and sigma", func(t *testing.T) {
		r := compute(t, []float64{0, s}, bbands.Options{Period: 2, Multiplier: 1})
		assertRow(t, r, 1, [5]float64{0, s, 0, 1, 2}, [3]bool{true, true, true}, 0)
		r = compute(t, []float64{-s, 0}, bbands.Options{Period: 2, Multiplier: 1})
		assertRow(t, r, 1, [5]float64{math.Copysign(0, -1), 0, -s, 1, 0}, [3]bool{true, true, false}, 0)
	})
	t.Run("width exceeds binary64 but outputs fit", func(t *testing.T) {
		r := compute(t, []float64{-maxN / 2, maxN}, bbands.Options{Period: 2, Multiplier: 1})
		assertRow(t, r, 1, [5]float64{maxN / 4, maxN, -maxN / 2, 1, 6}, [3]bool{true, true, true}, 0)
	})
	t.Run("underflow ratios remain defined", func(t *testing.T) {
		r := compute(t, []float64{1, 1 + math.Ldexp(1, -51), 1 + math.Ldexp(1, -52)}, bbands.Options{Period: 3, Multiplier: s})
		assertBits(t, r.PercentB[2], 0.5, "centered PB")
		assertBits(t, r.Bandwidth[2], 0, "underflow BW")
		mustEqualBool(t, r.BandwidthValid[2], true, "defined underflow")
	})
}

// TestBBands_OverflowAtomic checks each reachable output overflow category, including a late failure.
// A previously computed prefix must never escape a failed batch.
func TestBBands_OverflowAtomic(t *testing.T) {
	maxN, s := math.MaxFloat64, math.SmallestNonzeroFloat64
	cases := []struct {
		name string
		x    []float64
		o    bbands.Options
	}{
		{"upper", []float64{maxN / 2, maxN}, bbands.Options{Period: 2, Multiplier: 2}},
		{"lower", []float64{-maxN / 2, -maxN}, bbands.Options{Period: 2, Multiplier: 2}},
		{"percent positive", []float64{1, 2}, bbands.Options{Period: 2, Multiplier: s}},
		{"percent negative", []float64{2, 1}, bbands.Options{Period: 2, Multiplier: s}},
		{"bandwidth", []float64{-1, 1, s}, bbands.Options{Period: 3, Multiplier: 1}},
		{"upper beyond max but rounds to max", []float64{math.Nextafter(maxN, 0), maxN}, bbands.Options{Period: 2, Multiplier: math.Nextafter(1, 2)}},
		{"lower beyond max but rounds to max", []float64{-math.Nextafter(maxN, 0), -maxN}, bbands.Options{Period: 2, Multiplier: math.Nextafter(1, 2)}},
		{"later window", []float64{1, 1, maxN}, bbands.Options{Period: 2, Multiplier: 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := bbands.Compute(context.Background(), tc.x, tc.o)
			mustNilState(t, r, true, "atomic overflow")
			mustErrorIs(t, err, bbands.ErrOverflow)
		})
	}
}

// TestBBands_OwnershipAndCausality checks detached channels, detached calls and immutable input.
// Mutating future observations must leave every already-computable prefix bit-identical.
func TestBBands_OwnershipAndCausality(t *testing.T) {
	x := quotes(40)
	original := append([]float64(nil), x...)
	o := bbands.Options{Period: 5, DDOF: 1, Multiplier: 2}
	a, b := compute(t, x, o), compute(t, x, o)
	assertSame(t, a, b, len(x))
	for i := range x {
		assertBits(t, x[i], original[i], "input unchanged")
	}
	for j, c := range channels(a) {
		old := channels(b)[j][10]
		c[10] = 1234567
		assertBits(t, channels(b)[j][10], old, "separate calls")
		for k, other := range channels(a) {
			if j != k && other[10] == 1234567 && k > j {
				t.Fatal("aliased channels")
			}
		}
	}
	for j, m := range masks(a) {
		m[10] = false
		mustEqualBool(t, masks(b)[j][10], true, "separate masks")
		for k, other := range masks(a) {
			if k > j {
				mustEqualBool(t, other[10], true, "independent masks")
			}
		}
	}
	for i := range x {
		assertBits(t, x[i], original[i], "result does not alias input")
	}
	// Future mutations cannot alter a previously computable prefix.
	for i := 20; i < len(x); i++ {
		x[i] *= 3
	}
	c := compute(t, x, o)
	assertSame(t, b, c, 20)
	assertSame(t, b, compute(t, original, o), len(original))
}

// TestBBands_CancellationEveryStage injects deterministic cancellation through the context contract.
// Compact, wide, validation and warmup paths must all return nil on cancellation.
func TestBBands_CancellationEveryStage(t *testing.T) {
	for _, tc := range []struct{ n, p, polls int }{{1, 1, 6}, {1300, 1300, 11}, {1, 5, 4}, {1300, 5, 5}} {
		for at := 1; at <= tc.polls; at++ {
			t.Run(fmt.Sprintf("n%d/p%d/poll%d", tc.n, tc.p, at), func(t *testing.T) {
				c, cancel := pollContext(at)
				defer cancel()
				x := quotes(tc.n)
				r, err := bbands.Compute(c, x, bbands.Options{Period: tc.p, Multiplier: 2})
				mustNilState(t, r, true, "cancellation atomic")
				mustErrorIs(t, err, context.Canceled)
			})
		}
	}
}

// TestResult_IsNilInterface checks nil-state behavior through the core.Nilable method shape.
// A typed nil pointer, zero-value result and successful empty result are distinct states.
func TestResult_IsNilInterface(t *testing.T) {
	var r *bbands.Result
	var iface interface{ IsNil() bool } = r
	mustEqualBool(t, iface == nil, false, "typed nil interface is itself non-nil")
	mustNilState(t, iface, true, "typed nil")
	mustEqualBool(t, r.IsNil(), true, "direct nil receiver")
	iface = &bbands.Result{}
	mustEqualBool(t, iface.IsNil(), false, "non-nil zero value through interface")
	mustNilState(t, &bbands.Result{}, false, "zero value")
	mustNilState(t, compute(t, nil, bbands.Options{Period: 1, Multiplier: 1}), false, "empty result")
}

// TestBBands_BandwidthStrictBoundary checks exact output range near MaxFloat64.
// Rounding to a finite endpoint cannot legitimize a mathematically out-of-range ratio.
func TestBBands_BandwidthStrictBoundary(t *testing.T) {
	maxN, smallest := math.MaxFloat64, math.SmallestNonzeroFloat64
	opts := bbands.Options{Period: 2, Multiplier: maxN / 2}
	high := math.Ldexp(1, -100)
	for _, low := range []float64{0, smallest} {
		r := compute(t, []float64{low, high}, opts)
		assertBits(t, r.Bandwidth[1], maxN, "width rounds to max")
		mustEqualBool(t, r.BandwidthValid[1], true, "width defined")
	}
	r, err := bbands.Compute(context.Background(), []float64{-smallest, high}, opts)
	mustNilState(t, r, true, "exact bandwidth exceeds max")
	mustErrorIs(t, err, bbands.ErrOverflow)
}

// TestBBands_CompactAccumulatorBounds protects the extreme compact centered residual.
// Signed products must not wrap and a carry into the third square limb must be retained.
func TestBBands_CompactAccumulatorBounds(t *testing.T) {
	maxN := math.MaxFloat64
	for _, negative := range []bool{false, true} {
		x := make([]float64, 512)
		v := maxN
		if negative {
			v = -v
		}
		for i := range x {
			x[i] = v
		}
		x[len(x)-1] = -v
		assertOracle(t, x, bbands.Options{Period: len(x), Multiplier: 1.0 / 64})
	}
	x := make([]float64, 512)
	for i := range x {
		if i%2 == 0 {
			x[i] = maxN
		} else {
			x[i] = -maxN
		}
	}
	assertOracle(t, x, bbands.Options{Period: 512, Multiplier: 0.75})
}

// TestBBands_ConcurrentIndependentCalls checks deterministic independent computations on immutable shared history.
// Workers return their outcomes to the owner goroutine for assertions.
func TestBBands_ConcurrentIndependentCalls(t *testing.T) {
	x := quotes(96)
	opts := bbands.Options{Period: 14, DDOF: 1, Multiplier: 2}
	want := compute(t, x, opts)
	type outcome struct {
		result *bbands.Result
		err    error
	}
	const workers = 8
	results := make(chan outcome, workers)
	for i := 0; i < workers; i++ {
		go func() {
			r, err := bbands.Compute(context.Background(), x, opts)
			results <- outcome{result: r, err: err}
		}()
	}
	for i := 0; i < workers; i++ {
		got := <-results
		if got.err != nil {
			t.Fatal(got.err)
		}
		assertSame(t, want, got.result, len(x))
	}
}
