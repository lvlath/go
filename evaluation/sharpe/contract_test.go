// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test protects the facade, status grammar and cancellation contract.
// All checks exercise public calls; no private kernel access or test-only exports are needed.
package sharpe_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/sharpe"
)

// TestSharpe_WrapperParity checks the complete canonical policy and all error categories.
func TestSharpe_WrapperParity(t *testing.T) {
	type computeFunc func(context.Context, []float64, []float64) (*sharpe.Result, error)
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	for _, mode := range []struct {
		name string
		opts sharpe.Options
		call computeFunc
	}{
		{"default", sharpe.Options{}, sharpe.ComputeDefault},
		{"population", sharpe.Options{DDOF: sharpe.DDOFPopulation, PeriodsPerYear: 12}, func(ctx context.Context, r, rf []float64) (*sharpe.Result, error) {
			return sharpe.ComputePopulation(ctx, r, rf, 12)
		}},
		{"sample", sharpe.Options{DDOF: sharpe.DDOFSample, PeriodsPerYear: .25}, func(ctx context.Context, r, rf []float64) (*sharpe.Result, error) {
			return sharpe.ComputeSample(ctx, r, rf, .25)
		}},
		{"population invalid", sharpe.Options{PeriodsPerYear: -1}, func(ctx context.Context, r, rf []float64) (*sharpe.Result, error) {
			return sharpe.ComputePopulation(ctx, r, rf, -1)
		}},
		{"sample invalid", sharpe.Options{DDOF: 1, PeriodsPerYear: math.Inf(-1)}, func(ctx context.Context, r, rf []float64) (*sharpe.Result, error) {
			return sharpe.ComputeSample(ctx, r, rf, math.Inf(-1))
		}},
	} {
		t.Run(mode.name, func(t *testing.T) {
			for _, tc := range []struct {
				name  string
				ctx   context.Context
				r, rf []float64
			}{
				{"defined", ctx, []float64{1, -2, 4}, []float64{.01, .02, .03}},
				{"zero mean", ctx, []float64{1, -1}, []float64{0, 0}},
				{"constant", ctx, []float64{1, 2}, []float64{0, 1}},
				{"empty", ctx, nil, []float64{}},
				{"one", ctx, []float64{1}, []float64{0}},
				{"shape", ctx, []float64{1}, nil},
				{"nonfinite", ctx, []float64{1}, []float64{math.Inf(1)}},
				{"overflow", ctx, []float64{math.MaxFloat64, math.MaxFloat64}, []float64{0, math.SmallestNonzeroFloat64}},
				{"nil context", nil, nil, nil},
				{"canceled", canceled, nil, nil},
			} {
				t.Run(tc.name, func(t *testing.T) {
					want, wantErr := sharpe.Compute(tc.ctx, tc.r, tc.rf, mode.opts)
					got, err := mode.call(tc.ctx, tc.r, tc.rf)
					if wantErr != nil {
						if got != nil || !errors.Is(err, wantErr) {
							t.Fatalf("wrapper result=%+v err=%v want %v", got, err, wantErr)
						}
						return
					}
					if err != nil {
						t.Fatal(err)
					}
					requireSameResult(t, got, want)
				})
			}
		})
	}
}

// TestSharpe_UndefinedMatrix tests both DDOF policies and every unavailable channel.
func TestSharpe_UndefinedMatrix(t *testing.T) {
	negZero := math.Copysign(0, -1)
	for _, ddof := range []int{sharpe.DDOFPopulation, sharpe.DDOFSample} {
		for _, k := range []float64{0, negZero, .25, 252, math.MaxFloat64} {
			o := sharpe.Options{DDOF: ddof, PeriodsPerYear: k}
			for _, tc := range []struct {
				r, rf  []float64
				reason string
			}{
				{nil, []float64{}, sharpe.ReasonInsufficient},
				{[]float64{}, nil, sharpe.ReasonInsufficient},
				{[]float64{math.MaxFloat64}, []float64{-math.MaxFloat64}, sharpe.ReasonInsufficient},
				{[]float64{0, negZero}, []float64{negZero, 0}, sharpe.ReasonZeroVariance},
				{[]float64{1, 2, 3}, []float64{0, 1, 2}, sharpe.ReasonZeroVariance},
				{[]float64{-1, -2, -3}, []float64{0, -1, -2}, sharpe.ReasonZeroVariance},
			} {
				got, err := sharpe.Compute(context.Background(), tc.r, tc.rf, o)
				if err != nil {
					t.Fatal(err)
				}
				requireSameResult(t, got, &sharpe.Result{Count: len(tc.r), Reason: tc.reason})
			}
		}
	}
}

// TestSharpe_ValidationAndCancellationBoundaries protects precedence and final publication.
func TestSharpe_ValidationAndCancellationBoundaries(t *testing.T) {
	ctx := context.Background()
	expired, cancel := context.WithDeadline(ctx, time.Unix(0, 0))
	defer cancel()
	failure(expired, t, []float64{math.NaN()}, nil, sharpe.Options{DDOF: 9}, context.DeadlineExceeded)
	failure(ctx, t, nil, []float64{math.Inf(-1)}, sharpe.Options{}, sharpe.ErrShape)
	failure(ctx, t, nil, nil, sharpe.Options{PeriodsPerYear: math.Inf(-1)}, sharpe.ErrInvalidOption)
	for _, n := range []int{0, 1, 2, 1023, 1024, 1025, 2048, 2049} {
		r, rf := fixture(n)
		// One initial poll, ceil(n/1024) scan polls and one publication poll.
		finalPoll := 2 + (n+1023)/1024
		for stop := 1; stop <= finalPoll; stop++ {
			failure(pollContext(t, stop), t, r, rf, sharpe.Options{PeriodsPerYear: 12}, context.Canceled)
		}
		c := pollContext(t, finalPoll+1)
		if g, err := sharpe.Compute(c, r, rf, sharpe.Options{}); err != nil || g == nil || c.calls != finalPoll {
			t.Fatalf("n=%d polls=%d want %d result=%+v err=%v", n, c.calls, finalPoll, g, err)
		}
	}
	r, rf := fixture(1025)
	rf[1024] = math.NaN()
	failure(pollContext(t, 3), t, r, rf, sharpe.Options{}, context.Canceled)
	failure(pollContext(t, 4), t, r, rf, sharpe.Options{}, sharpe.ErrNonFinite)
	failure(pollContext(t, 3), t, []float64{1, 1}, []float64{0, 0}, sharpe.Options{}, context.Canceled)
}

// TestSharpe_OwnershipAndConcurrentReadOnlyCalls checks nonmutation and detached result values.
func TestSharpe_OwnershipAndConcurrentReadOnlyCalls(t *testing.T) {
	r, rf := fixture(64)
	beforeR, beforeRF := slices.Clone(r), slices.Clone(rf)
	o := sharpe.Options{DDOF: 1, PeriodsPerYear: 12}
	want, err := oracleResult(t, r, rf, o)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		t.Run("reader", func(t *testing.T) {
			t.Parallel()
			got, err := sharpe.Compute(context.Background(), r, rf, o)
			if err != nil {
				t.Fatal(err)
			}
			requireSameResult(t, got, want)
			got.Value = 999 // Each goroutine owns its result, not a shared object.
			if !slices.Equal(r, beforeR) || !slices.Equal(rf, beforeRF) {
				t.Fatal("input mutation")
			}
		})
	}
}

// TestSharpe_ExactCommonShiftAndPairPermutation preserves the exact excess values.
func TestSharpe_ExactCommonShiftAndPairPermutation(t *testing.T) {
	r := []float64{1, 3, -2, 5, 0}
	rf := []float64{.5, 1, -.25, 2, .25}
	o := sharpe.Options{DDOF: 1, PeriodsPerYear: 12}
	want, err := oracleResult(t, r, rf, o)
	if err != nil {
		t.Fatal(err)
	}
	for i := range r {
		r[i] += 1024
		rf[i] += 1024
	}
	slices.Reverse(r)
	slices.Reverse(rf)
	got, err := sharpe.Compute(context.Background(), r, rf, o)
	if err != nil {
		t.Fatal(err)
	}
	requireSameResult(t, got, want)
	for i := range r {
		r[i] = -r[i]
		rf[i] = -rf[i]
	}
	got, err = sharpe.Compute(context.Background(), r, rf, o)
	if err != nil {
		t.Fatal(err)
	}
	want.Value = -want.Value
	want.Annualized = -want.Annualized
	requireSameResult(t, got, want)
}

// FuzzSharpeOracle exercises the complete public result and error grammar on raw float bits.
func FuzzSharpeOracle(f *testing.F) {
	f.Add(uint64(0), uint64(1), uint64(2), uint64(3), uint64(0), uint8(0), 0)
	f.Add(math.Float64bits(1), math.Float64bits(-1), uint64(0), uint64(0), math.Float64bits(12), uint8(0), 1)
	f.Add(math.Float64bits(math.MaxFloat64), math.Float64bits(math.MaxFloat64), uint64(1), uint64(0), math.Float64bits(1), uint8(0), 0)
	f.Fuzz(func(t *testing.T, a, b, c, d, k uint64, shape uint8, ddof int) {
		r := []float64{math.Float64frombits(a), math.Float64frombits(b)}
		rf := []float64{math.Float64frombits(c), math.Float64frombits(d)}
		switch shape % 4 {
		case 1:
			r = r[:1]
			rf = rf[:1]
		case 2:
			r = nil
			rf = nil
		case 3:
			rf = rf[:1]
		}
		o := sharpe.Options{DDOF: ddof, PeriodsPerYear: math.Float64frombits(k)}
		if (ddof != 0 && ddof != 1) || math.IsNaN(o.PeriodsPerYear) || math.IsInf(o.PeriodsPerYear, 0) || o.PeriodsPerYear < 0 {
			failure(context.Background(), t, r, rf, o, sharpe.ErrInvalidOption)
			return
		}
		if len(r) != len(rf) {
			failure(context.Background(), t, r, rf, o, sharpe.ErrShape)
			return
		}
		for i, x := range r {
			if math.IsNaN(x) || math.IsInf(x, 0) || math.IsNaN(rf[i]) || math.IsInf(rf[i], 0) {
				failure(context.Background(), t, r, rf, o, sharpe.ErrNonFinite)
				return
			}
		}
		checkOracle(t, r, rf, o)
	})
}
