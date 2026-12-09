// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test defends the exported mathematical and error contract.
// Golden vectors, exact range witnesses and cancellation use only public operations.
package sortino_test

import (
	"context"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/sortino"
)

// TestSortino_MixedGolden checks full-count normalization on the minimal mixed golden vector.
// The expected root is nearest-even, not a doubly rounded division.
func TestSortino_MixedGolden(t *testing.T) {
	for _, values := range [][]float64{{-0.1, 0.2}, {-1, 2}} {
		// sqrt(1/2) is nearest-even, unlike the doubly rounded 1/math.Sqrt(2).
		mustResult(t, excess(t, values, 0), sortino.Result{Value: math.Sqrt(0.5), Valid: true, Count: 2})
	}
}

// TestSortino_NegativeConstant verifies exact -1 across length and magnitude, including one observation.
// Positive K scales that exact constant rather than imposing variance readiness.
func TestSortino_NegativeConstant(t *testing.T) {
	for _, values := range [][]float64{{-2}, {-2, -2}, {-7, -7, -7}, {-math.SmallestNonzeroFloat64}, {-math.MaxFloat64}} {
		mustResult(t, excess(t, values, 4), sortino.Result{Value: -1, Annualized: -2, Valid: true, AnnualizedValid: true, Count: len(values)})
	}
	mustResult(t, evaluate(t, []float64{-math.MaxFloat64}, []float64{math.MaxFloat64}, 0), sortino.Result{Value: -1, Valid: true, Count: 1})
}

// TestSortino_AllNonNegativeZeroDownside anchors both undefined flags and canonical positive zeros.
// A wide positive excess cannot make an undefined result overflow.
func TestSortino_AllNonNegativeZeroDownside(t *testing.T) {
	for _, values := range [][]float64{{1, 2}, {0, 0}, {1}, {math.Copysign(0, -1)}, {math.MaxFloat64}} {
		mustResult(t, excess(t, values, 252), sortino.Result{Reason: sortino.ReasonZeroDownside, Count: len(values)})
	}
	mustResult(t, evaluate(t, []float64{math.MaxFloat64}, []float64{-math.MaxFloat64}, math.MaxFloat64), sortino.Result{Reason: sortino.ReasonZeroDownside, Count: 1})
}

// TestSortino_ZeroMean distinguishes an exact zero ratio from a zero downside denominator.
func TestSortino_ZeroMean(t *testing.T) {
	mustResult(t, excess(t, []float64{-1, 1}, 8), sortino.Result{Valid: true, AnnualizedValid: true, Count: 2})
}

// TestSortino_CountAllN ensures zero and positive excess contribute to the full normalizing count.
func TestSortino_CountAllN(t *testing.T) {
	mustResult(t, excess(t, []float64{-1, 0, 0, 3}, 0), sortino.Result{Value: 1, Valid: true, Count: 4})
}

// TestSortino_VariableTarget checks that the matched target enters both numerical moments.
func TestSortino_VariableTarget(t *testing.T) {
	mustResult(t, evaluate(t, []float64{2, 2}, []float64{3, 0}, 0), sortino.Result{Value: math.Sqrt(0.5), Valid: true, Count: 2})
}

// TestSortino_ExtremeExcessNoOverflow rejects premature overflow for exact excess beyond binary64 range.
func TestSortino_ExtremeExcessNoOverflow(t *testing.T) {
	m := math.MaxFloat64
	mustResult(t, evaluate(t, []float64{m, -m}, []float64{-m, m}, 8), sortino.Result{Valid: true, AnnualizedValid: true, Count: 2})
	// A unit residual between cancelling extremes must survive the scan.
	returns := []float64{m, 1, -m}
	checkOracle(t, returns, make([]float64, 3), 16)
	if excess(t, returns, 0).Value == 0 {
		t.Fatal("unit residual vanished")
	}
	// The downside RMS itself would round to zero; the ratio is defined.
	mustResult(t, excess(t, []float64{-math.SmallestNonzeroFloat64, 0, 0, 0, 0, 0, 0, 0, 0}, 9), sortino.Result{Value: -1.0 / 3, Annualized: -1, Valid: true, AnnualizedValid: true, Count: 9})
}

// TestSortino_Annualization checks conditional scaling and independent rounding.
func TestSortino_Annualization(t *testing.T) {
	mustResult(t, excess(t, []float64{-1, 2}, 8), sortino.Result{Value: math.Sqrt(0.5), Annualized: 2, Valid: true, AnnualizedValid: true, Count: 2})
	mustResult(t, excess(t, []float64{-1}, 0.25), sortino.Result{Value: -1, Annualized: -0.5, Valid: true, AnnualizedValid: true, Count: 1})
	mustResult(t, excess(t, []float64{-1}, math.Copysign(0, -1)), sortino.Result{Value: -1, Valid: true, Count: 1})
	checkOracle(t, []float64{-1, 2}, []float64{0, 0}, math.SmallestNonzeroFloat64)
}

// TestSortino_EmptyInsufficient admits every nil/allocated-empty combination with identical status.
func TestSortino_EmptyInsufficient(t *testing.T) {
	for _, r := range [][]float64{nil, {}} {
		for _, target := range [][]float64{nil, {}} {
			mustResult(t, evaluate(t, r, target, 12), sortino.Result{Reason: sortino.ReasonInsufficient})
		}
	}
}

// TestSortino_ValidationErrors anchors sentinel precedence before analytical classification.
// No partially usable result may escape on either admission or finite-input failure.
func TestSortino_ValidationErrors(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, finish := context.WithDeadline(ctx, time.Unix(0, 0))
	defer finish()
	for _, tc := range []struct {
		name      string
		ctx       context.Context
		r, target []float64
		k         float64
		want      error
		also      error
	}{
		{"nil context first", nil, []float64{math.NaN()}, nil, -1, sortino.ErrNilContext, nil},
		{"canceled first", canceled, []float64{math.NaN()}, nil, -1, context.Canceled, nil},
		{"expired", expired, nil, nil, 0, context.DeadlineExceeded, nil},
		{"negative K", ctx, []float64{math.NaN()}, nil, -1, sortino.ErrInvalidOption, nil},
		{"NaN K", ctx, nil, nil, math.NaN(), sortino.ErrInvalidOption, nil},
		{"positive Inf K", ctx, nil, nil, math.Inf(1), sortino.ErrInvalidOption, nil},
		{"negative Inf K", ctx, nil, nil, math.Inf(-1), sortino.ErrInvalidOption, nil},
		{"missing target", ctx, []float64{math.NaN()}, nil, 0, sortino.ErrShape, sortino.ErrNilInput},
		{"missing returns", ctx, nil, []float64{math.NaN()}, 0, sortino.ErrShape, sortino.ErrNilInput},
		{"shape before finite", ctx, []float64{math.NaN()}, []float64{}, 0, sortino.ErrShape, nil},
		{"NaN return", ctx, []float64{math.NaN()}, []float64{0}, 0, sortino.ErrNonFinite, nil},
		{"positive Inf return", ctx, []float64{math.Inf(1)}, []float64{0}, 0, sortino.ErrNonFinite, nil},
		{"negative Inf return", ctx, []float64{math.Inf(-1)}, []float64{0}, 0, sortino.ErrNonFinite, nil},
		{"NaN target", ctx, []float64{0}, []float64{math.NaN()}, 0, sortino.ErrNonFinite, nil},
		{"positive Inf target", ctx, []float64{0}, []float64{math.Inf(1)}, 0, sortino.ErrNonFinite, nil},
		{"negative Inf target", ctx, []float64{0}, []float64{math.Inf(-1)}, 0, sortino.ErrNonFinite, nil},
		{"late invalid before zero downside", ctx, []float64{1, 2, math.NaN()}, []float64{0, 0, 0}, 12, sortino.ErrNonFinite, nil},
		{"late invalid before overflow", ctx, []float64{-math.SmallestNonzeroFloat64, math.MaxFloat64, math.NaN()}, []float64{0, 0, 0}, 0, sortino.ErrNonFinite, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := sortino.Compute(tc.ctx, tc.r, tc.target, sortino.Options{PeriodsPerYear: tc.k})
			mustErrorIs(t, err, tc.want)
			mustNilState(t, got, true, "atomic error")
			if tc.also != nil {
				mustErrorIs(t, err, tc.also)
			}
		})
	}
}

// TestSortino_OverflowAndExactUpperBoundary checks the strict finite endpoint and atomic annualization overflow.
func TestSortino_OverflowAndExactUpperBoundary(t *testing.T) {
	m := math.MaxFloat64
	s := math.SmallestNonzeroFloat64
	mustResult(t, excess(t, []float64{-0.5, 0.5, m, 0}, 1), sortino.Result{Value: m, Annualized: m, Valid: true, AnnualizedValid: true, Count: 4})
	for _, tc := range []struct {
		r []float64
		k float64
	}{
		{[]float64{-s, m}, 0},           // exponent above range
		{[]float64{-0.5, 0.5, m, s}, 0}, // exact just above Max, even though it would round down
		{[]float64{-0.5, 0.5, m, 0}, 4}, // annual overflow only
		{[]float64{-s, m}, s},           // base overflow cannot be hidden by annual scaling
	} {
		got, err := sortino.Compute(context.Background(), tc.r, make([]float64, len(tc.r)), sortino.Options{PeriodsPerYear: tc.k})
		mustErrorIs(t, err, sortino.ErrOverflow)
		mustNilState(t, got, true, "overflow atomicity")
		checkOracle(t, tc.r, make([]float64, len(tc.r)), tc.k)
	}
}

// TestSortino_RoundingMidpointsAndUnderflow covers ties-to-even, binade carry, subnormal rounding and zero recovery.
func TestSortino_RoundingMidpointsAndUnderflow(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	u := math.Ldexp(1, -52)
	for _, tc := range []struct {
		r    []float64
		want float64
	}{
		{[]float64{-1, 1, 2, u}, 1},                    // even lower midpoint
		{[]float64{-1, 1, 2, 3 * u}, 1 + 2*u},          // odd lower midpoint
		{[]float64{-1, 1, math.Nextafter(4, 0), u}, 2}, // carry into next binade
		{[]float64{-1, 1, s, 0}, 0},                    // half minimum subnormal
		{[]float64{-1, 1, 3 * s, 0}, 2 * s},            // odd subnormal midpoint
		{[]float64{-1, 1, -s, 0}, 0},                   // negative tiny -> canonical +0
		{[]float64{-1, 1, math.Nextafter(2*math.Ldexp(1, -1022), 0), 0}, math.Ldexp(1, -1022)},    // exact normal/subnormal midpoint
		{[]float64{-1, 1, 2 * math.Ldexp(1, -1022), -s}, math.Nextafter(math.Ldexp(1, -1022), 0)}, // extra negative term makes denominator strictly larger
	} {
		mustBits(t, excess(t, tc.r, 0).Value, tc.want, "midpoint")
		checkOracle(t, tc.r, make([]float64, len(tc.r)), 0)
	}
	mustResult(t, excess(t, []float64{-1, 1, s, 0}, 4), sortino.Result{Valid: true, AnnualizedValid: true, Annualized: s, Count: 4})
	mustResult(t, excess(t, []float64{-1, 1, -s, 0}, 16), sortino.Result{Valid: true, AnnualizedValid: true, Annualized: -2 * s, Count: 4})
}

// TestResult_IsNilInterface checks structural nilability separately from computed analytical status.
func TestResult_IsNilInterface(t *testing.T) {
	var r *sortino.Result
	var v interface{ IsNil() bool } = r
	mustEqualBool(t, v.IsNil(), true, "typed nil")
	mustEqualBool(t, (&sortino.Result{}).IsNil(), false, "zero struct")
	mustEqualBool(t, excess(t, nil, 0).IsNil(), false, "undefined result")
	v = excess(t, []float64{-1, 1}, 0)
	mustEqualBool(t, v.IsNil(), false, "defined zero result")
	// The Nilable protocol must not allocate on a typed-nil receiver.
	var typedNil interface{ IsNil() bool } = r
	if allocations := testing.AllocsPerRun(100, func() { _ = typedNil.IsNil() }); allocations != 0 {
		t.Fatalf("IsNil allocated %g times per call", allocations)
	}
}

// TestSortino_Cancellation uses deterministic logical polls instead of time-based races.
func TestSortino_Cancellation(t *testing.T) {
	for _, tc := range []struct {
		n, at   int
		defined bool
	}{
		{0, 2, false},   // empty publication
		{1, 2, true},    // first scan poll
		{1, 3, true},    // defined publication
		{1, 3, false},   // undefined publication
		{2049, 3, true}, // index 1024
		{2049, 4, true}, // index 2048
		{2049, 5, true}, // after finalization
	} {
		base, cancel := context.WithCancel(context.Background())
		ctx := &pollContext{Context: base, cancel: cancel, at: tc.at}
		r, target := fixture(tc.n)
		if !tc.defined {
			clear(r)
			clear(target)
		}
		got, err := sortino.Compute(ctx, r, target, sortino.Options{PeriodsPerYear: 12})
		cancel()
		mustErrorIs(t, err, context.Canceled)
		mustNilState(t, got, true, "cancellation atomicity")
		mustEqualInt(t, ctx.polls, tc.at, "poll count")
	}
	// A bad pair already observed before the next cancellation poll wins.
	base, cancel := context.WithCancel(context.Background())
	defer cancel()
	ctx := &pollContext{Context: base, cancel: cancel, at: 3}
	r, target := fixture(2049)
	r[1] = math.NaN()
	got, err := sortino.Compute(ctx, r, target, sortino.Options{})
	mustErrorIs(t, err, sortino.ErrNonFinite)
	mustNilState(t, got, true, "observed input failure")
}

// TestSortino_OwnershipConcurrentCalls checks isolated results from concurrent reads of stable inputs.
func TestSortino_OwnershipConcurrentCalls(t *testing.T) {
	r, target := fixture(64)
	r0, t0 := slices.Clone(r), slices.Clone(target)
	want := *evaluate(t, r, target, 12)
	var wg sync.WaitGroup
	type outcome struct {
		result *sortino.Result
		err    error
	}
	out := make(chan outcome, 8)
	for i := 0; i < cap(out); i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := sortino.Compute(context.Background(), r, target, sortino.Options{PeriodsPerYear: 12})
			out <- outcome{got, err}
		}()
	}
	wg.Wait()
	close(out)
	for v := range out {
		if v.err != nil {
			t.Fatal(v.err)
		}
		mustResult(t, v.result, want)
		v.result.Value = 42
	}
	if !slices.Equal(r, r0) || !slices.Equal(target, t0) {
		t.Fatal("input mutated")
	}
	first := evaluate(t, r, target, 12)
	second := evaluate(t, r, target, 12)
	clear(r)
	clear(target)
	mustResult(t, first, want)
	first.Value = 42
	mustResult(t, second, want)
}
