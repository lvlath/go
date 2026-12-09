// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test verifies the public golden vectors and regression laws.
// Exact bits, error identity and readiness remain independent assertions.
package sharpe_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/sharpe"
)

// TestSharpe_SampleSD protects Bessel correction on a known exact ratio.
func TestSharpe_SampleSD(t *testing.T) {
	check(t, []float64{1, 2, 3}, make([]float64, 3), sharpe.Options{DDOF: 1}, 2, 0)
}

// TestSharpe_PopulationSD protects the zero-value population denominator.
func TestSharpe_PopulationSD(t *testing.T) {
	check(t, []float64{1, 2, 3}, make([]float64, 3), sharpe.Options{}, math.Sqrt(6), 0)
}

// TestSharpe_Annualized checks explicit annual scaling on a golden vector.
func TestSharpe_Annualized(t *testing.T) {
	check(t, []float64{1, 2, 3}, make([]float64, 3), sharpe.Options{DDOF: 1, PeriodsPerYear: 12}, 2, 2*math.Sqrt(12))
}

// TestSharpe_ZeroVarianceUndefined checks exact constant excess across zero, signs and extremes.
func TestSharpe_ZeroVarianceUndefined(t *testing.T) {
	for _, v := range []float64{0, 1, -1, math.MaxFloat64} {
		undefined(t, []float64{v, v}, []float64{-v, -v}, sharpe.ReasonZeroVariance)
	}
}

// TestSharpe_InsufficientData preserves non-error undefined statuses for short batches.
func TestSharpe_InsufficientData(t *testing.T) {
	undefined(t, nil, nil, sharpe.ReasonInsufficient)
	undefined(t, []float64{1}, []float64{0}, sharpe.ReasonInsufficient)
}

// TestSharpe_NonFiniteTakesPrecedence rejects invalid operands even for one observation.
func TestSharpe_NonFiniteTakesPrecedence(t *testing.T) {
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		failure(context.Background(), t, []float64{v}, []float64{0}, sharpe.Options{}, sharpe.ErrNonFinite)
		failure(context.Background(), t, []float64{1}, []float64{v}, sharpe.Options{}, sharpe.ErrNonFinite)
	}
}

// TestSharpe_RiskFreeExactSubtraction compares decimal-looking binary64 inputs to exact rational truth.
func TestSharpe_RiskFreeExactSubtraction(t *testing.T) {
	r, rf := []float64{.03, .04, .05}, []float64{.02, .02, .02}
	o := sharpe.Options{DDOF: 1, PeriodsPerYear: 12}
	v, a := oracle(t, r, rf, o)
	check(t, r, rf, o, v, a)
}

// TestSharpe_HugeExcessNoOverflow preserves valid zero when individual exact excesses exceed binary64.
func TestSharpe_HugeExcessNoOverflow(t *testing.T) {
	m := math.MaxFloat64
	check(t, []float64{m, -m}, []float64{-m, m}, sharpe.Options{PeriodsPerYear: 252}, 0, 0)
}

// TestSharpe_ShiftedLargeOffset protects variance that ordinary floating raw moments can destroy.
func TestSharpe_ShiftedLargeOffset(t *testing.T) {
	r := []float64{1e16, 1e16 + 2, 1e16 + 6}
	rf := make([]float64, 3)
	o := sharpe.Options{DDOF: 1}
	v, a := oracle(t, r, rf, o)
	check(t, r, rf, o, v, a)
}

// TestSharpe_ValidationErrors checks the precedence of context, policy and shape failures.
func TestSharpe_ValidationErrors(t *testing.T) {
	ctx := context.Background()
	for _, o := range []sharpe.Options{{DDOF: 2}, {DDOF: -1}, {PeriodsPerYear: -1}, {PeriodsPerYear: math.NaN()}, {PeriodsPerYear: math.Inf(1)}} {
		failure(ctx, t, []float64{math.NaN()}, nil, o, sharpe.ErrInvalidOption)
	}
	failure(ctx, t, []float64{math.NaN()}, nil, sharpe.Options{}, sharpe.ErrShape)
	failure(nil, t, nil, nil, sharpe.Options{DDOF: 2}, sharpe.ErrNilContext)
}

// TestResult_IsNilInterface checks typed-nil semantics through the structural Nilable interface.
func TestResult_IsNilInterface(t *testing.T) {
	var r *sharpe.Result
	var n interface{ IsNil() bool } = r
	if !n.IsNil() || (&sharpe.Result{}).IsNil() {
		t.Fatal("nil state")
	}
}

// TestSharpe_Cancellation exercises already-canceled and deterministic in-scan contexts.
func TestSharpe_Cancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	failure(ctx, t, nil, nil, sharpe.Options{DDOF: 2}, context.Canceled)
	r, rf := fixture(2049)
	for _, stop := range []int{2, 3, 5} {
		failure(pollContext(t, stop), t, r, rf, sharpe.Options{}, context.Canceled)
	}
}

// TestSharpe_Overflow rejects both an unrepresentable base ratio and a requested annualized overflow.
func TestSharpe_Overflow(t *testing.T) {
	m := math.MaxFloat64
	s := math.SmallestNonzeroFloat64
	failure(context.Background(), t, []float64{m, m}, []float64{0, s}, sharpe.Options{}, sharpe.ErrOverflow)
	failure(context.Background(), t, []float64{1, 1}, []float64{0, 1e-200}, sharpe.Options{PeriodsPerYear: m}, sharpe.ErrOverflow)
}

// TestSharpe_OracleAndOwnership checks exact permutation/scale invariance and detached results.
func TestSharpe_OracleAndOwnership(t *testing.T) {
	r, rf := fixture(47)
	o := sharpe.Options{DDOF: 1, PeriodsPerYear: .25}
	v, a := oracle(t, r, rf, o)
	check(t, r, rf, o, v, a)
	for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {
		r[i], r[j] = r[j], r[i]
		rf[i], rf[j] = rf[j], rf[i]
	}
	check(t, r, rf, o, v, a)
	for i := range r {
		r[i] *= 2
		rf[i] *= 2
	}
	check(t, r, rf, o, v, a)
	g, e := sharpe.Compute(context.Background(), r, rf, o)
	if e != nil {
		t.Fatal(e)
	}
	g.Value = 999
	check(t, r, rf, o, v, a)
}

// TestSharpe_Subnormal protects subnormal annualization and negative defined results.
func TestSharpe_Subnormal(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	r := []float64{1, -1, s}
	rf := make([]float64, 3)
	o := sharpe.Options{PeriodsPerYear: math.MaxFloat64}
	v, a := oracle(t, r, rf, o)
	check(t, r, rf, o, v, a)
	r = []float64{-3, -1}
	rf = make([]float64, 2)
	v, a = oracle(t, r, rf, sharpe.Options{})
	check(t, r, rf, sharpe.Options{}, v, a)
}

// FuzzCompute checks the public failure atomicity and finite-result boundary for raw binary64 bits.
func FuzzCompute(f *testing.F) {
	f.Add(uint64(0), uint64(1), uint64(2), uint64(3), 0)
	f.Fuzz(func(t *testing.T, a, b, c, d uint64, ddof int) {
		g, e := sharpe.Compute(context.Background(), []float64{math.Float64frombits(a), math.Float64frombits(b)}, []float64{math.Float64frombits(c), math.Float64frombits(d)}, sharpe.Options{DDOF: ddof})
		if e != nil {
			if g != nil {
				t.Fatal("partial result")
			}
			return
		}
		if g == nil || math.IsNaN(g.Value) || math.IsInf(g.Value, 0) {
			t.Fatal("invalid result")
		}
	})
}
