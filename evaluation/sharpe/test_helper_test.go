// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test verifies the public batch contract without private exports.
// Helpers preserve exact numeric checks, error identity and deterministic cancellation.
package sharpe_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/sharpe"
)

// check compares the complete defined result, including exact bits and readiness.
func check(t *testing.T, r, rf []float64, o sharpe.Options, want, annual float64) {
	t.Helper()
	got, err := sharpe.Compute(context.Background(), r, rf, o)
	if err != nil || got == nil {
		t.Fatalf("result=%+v error=%v", got, err)
	}
	if !got.Valid || got.Reason != "" || got.Count != len(r) || got.AnnualizedValid != (o.PeriodsPerYear > 0) || math.Float64bits(got.Value) != math.Float64bits(want) || math.Float64bits(got.Annualized) != math.Float64bits(annual) {
		t.Fatalf("got %+v want %g %g", got, want, annual)
	}
}

// failure asserts the canonical nil-result error protocol through errors.Is.
func failure(ctx context.Context, t *testing.T, r, rf []float64, o sharpe.Options, want error) {
	t.Helper()
	got, err := sharpe.Compute(ctx, r, rf, o)
	if got != nil || !errors.Is(err, want) {
		t.Fatalf("got %v %v want %v", got, err, want)
	}
}

// undefined checks all unavailable payloads, including canonical positive zero.
func undefined(t *testing.T, r, rf []float64, reason string) {
	t.Helper()
	g, e := sharpe.Compute(context.Background(), r, rf, sharpe.Options{DDOF: 1, PeriodsPerYear: 12})
	if e != nil || g == nil || *g != (sharpe.Result{Count: len(r), Reason: reason}) || math.Signbit(g.Value) || math.Signbit(g.Annualized) {
		t.Fatalf("got %+v %v", g, e)
	}
}

// countingContext triggers real cancellation at a chosen context poll.
// It is single-owner test instrumentation; the embedded context exposes Done and Err.
type countingContext struct {
	context.Context
	calls, stop int
	cancel      context.CancelFunc
}

// Err counts polling boundaries and delegates to a real canceled context.
func (c *countingContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

// fixture builds reproducible finite paired dyadic observations without network or embedded data.
func fixture(n int) ([]float64, []float64) {
	r, rf := make([]float64, n), make([]float64, n)
	for i := range r {
		r[i] = float64(i%31-13) / 1024
		rf[i] = float64(i%3) / 4096
	}
	return r, rf
}

// pollContext creates a deterministic cancellation trigger with a real Done channel.
func pollContext(t *testing.T, stop int) *countingContext {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return &countingContext{Context: ctx, stop: stop, cancel: cancel}
}

// requireSameResult checks every field and float bit, not just the numerical ratio.
func requireSameResult(t testing.TB, got, want *sharpe.Result) {
	t.Helper()
	if got == nil || want == nil || *got != *want || math.Float64bits(got.Value) != math.Float64bits(want.Value) || math.Float64bits(got.Annualized) != math.Float64bits(want.Annualized) {
		t.Fatalf("got %+v; want %+v", got, want)
	}
}

// oracle constructs exact excess, mean and central variance using a direct rational
// two-pass definition, independent of the production dyadic anchored moments.
func oracle(t testing.TB, r, rf []float64, o sharpe.Options) (float64, float64) {
	t.Helper()
	g, err := oracleResult(t, r, rf, o)
	if err != nil || !g.Valid {
		t.Fatalf("defined oracle expected, result=%+v err=%v", g, err)
	}
	return g.Value, g.Annualized
}

// oracleResult evaluates admitted finite, equal-length pairs by direct rational
// deviations. The oracle is intended for small tests, not production-sized workloads.
func oracleResult(t testing.TB, r, rf []float64, o sharpe.Options) (*sharpe.Result, error) {
	t.Helper()
	result := &sharpe.Result{Count: len(r)}
	if len(r) < 2 {
		result.Reason = sharpe.ReasonInsufficient
		return result, nil
	}
	e := make([]*big.Rat, len(r))
	sum := new(big.Rat)
	for i, x := range r {
		e[i] = new(big.Rat).Sub(new(big.Rat).SetFloat64(x), new(big.Rat).SetFloat64(rf[i]))
		sum.Add(sum, e[i])
	}
	mean := new(big.Rat).Quo(sum, big.NewRat(int64(len(r)), 1))
	variance := new(big.Rat)
	for _, x := range e {
		d := new(big.Rat).Sub(x, mean)
		variance.Add(variance, d.Mul(d, d))
	}
	variance.Quo(variance, big.NewRat(int64(len(r)-o.DDOF), 1))
	if variance.Sign() == 0 {
		result.Reason = sharpe.ReasonZeroVariance
		return result, nil
	}
	value, err := oracleRound(t, mean, variance, 1)
	if err != nil {
		return nil, err
	}
	result.Value, result.Valid = value, true
	if o.PeriodsPerYear > 0 {
		annual, err := oracleRound(t, mean, variance, o.PeriodsPerYear)
		if err != nil {
			return nil, err
		}
		result.Annualized, result.AnnualizedValid = annual, true
	}
	return result, nil
}

// oracleRound estimates mean/sqrt(variance)*sqrt(K) with increasing precision.
// A candidate is accepted only after an independent rational midpoint certificate;
// agreement between two approximate precisions alone is not proof at a tie.
func oracleRound(t testing.TB, mean, variance *big.Rat, k float64) (float64, error) {
	t.Helper()
	q := new(big.Rat).Mul(mean, mean)
	q.Quo(q, variance)
	q.Mul(q, new(big.Rat).SetFloat64(k))
	if compareSquare(q, math.MaxFloat64) > 0 {
		return 0, sharpe.ErrOverflow
	}
	if q.Sign() == 0 {
		return 0, nil
	}
	for _, prec := range []uint{128, 256, 512, 1024, 2048, 4096, 8192, 16384} {
		f := func(x *big.Rat) *big.Float { return new(big.Float).SetPrec(prec).SetRat(x) }
		sd := f(variance)
		sd.Sqrt(sd)
		v := f(mean)
		v.Abs(v)
		v.Quo(v, sd)
		factor := f(new(big.Rat).SetFloat64(k))
		v.Mul(v, factor.Sqrt(factor))
		guess, _ := v.Float64()
		for _, candidate := range []float64{guess, math.Nextafter(guess, 0), math.Nextafter(guess, math.Inf(1))} {
			if !certifiedRoot(q, candidate) {
				continue
			}
			if candidate != 0 && mean.Sign() < 0 {
				candidate = -candidate
			}
			return candidate, nil
		}
	}
	t.Fatalf("oracle failed to certify binary64 rounding (mean=%s variance=%s K=%g)", mean, variance, k)
	return 0, nil // Fatalf terminates the owning test goroutine.
}

// compareSquare compares q with the exact square of a finite binary64 candidate.
func compareSquare(q *big.Rat, x float64) int {
	v := new(big.Rat).SetFloat64(x)
	return q.Cmp(v.Mul(v, v))
}

// compareMidpoint compares q with the squared exact rational midpoint of two floats.
func compareMidpoint(q *big.Rat, a, b float64) int {
	mid := new(big.Rat).Add(new(big.Rat).SetFloat64(a), new(big.Rat).SetFloat64(b))
	mid.Quo(mid, big.NewRat(2, 1))
	return q.Cmp(mid.Mul(mid, mid))
}

// certifiedRoot independently proves that a candidate is in the nearest-even cell.
// The production kernel instead derives an integer lattice index via quotient and sqrt.
func certifiedRoot(q *big.Rat, x float64) bool {
	if math.IsNaN(x) || math.IsInf(x, 0) || x < 0 {
		return false
	}
	even := math.Float64bits(x)&1 == 0
	if x > 0 {
		cmp := compareMidpoint(q, math.Nextafter(x, 0), x)
		if cmp < 0 || (cmp == 0 && !even) {
			return false
		}
	}
	if x < math.MaxFloat64 {
		cmp := compareMidpoint(q, x, math.Nextafter(x, math.Inf(1)))
		if cmp > 0 || (cmp == 0 && !even) {
			return false
		}
	}
	return true
}

// checkOracle compares the whole canonical result or exact failure class to the independent oracle.
func checkOracle(t testing.TB, r, rf []float64, o sharpe.Options) {
	t.Helper()
	want, wantErr := oracleResult(t, r, rf, o)
	got, err := sharpe.Compute(context.Background(), r, rf, o)
	if wantErr != nil {
		if got != nil || !errors.Is(err, wantErr) {
			t.Fatalf("got %+v,%v; want nil,%v", got, err, wantErr)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	requireSameResult(t, got, want)
}

// basisPoint is the conversion from an integer quote in bps to a return fraction.
const basisPoint = 0.0001

// dailyStrategyFixture builds an illustrative 252-session P&L ledger with varying
// market regimes, two cost schedules, and explicit one/three-day funding accrual.
// It is not an exchange calendar or observed SOFR dataset. The synthetic blocks
// are independently prepared by the caller; the ratio receives only net fractions.
func dailyStrategyFixture() (baseline, candidate, funding []float64) {
	const sessionsPerMonth = 21
	// Gross daily shock shape (bps) includes losses, calm intervals and recovery days.
	shocks := [...]int{35, -22, 18, 41, -56, 11, 8, -27, 32, 15, -65, 29, 17, -10, 38, -19, 5, 23, -34, 14, 26}
	// Monthly drifts and volatility multipliers represent differing operating regimes.
	drift := [...]int{8, 5, 9, 3, -4, 7, 2, 6, -6, 8, 11, 4}
	volatility := [...]int{1, 1, 1, 2, 2, 1, 1, 2, 3, 1, 1, 2}
	// Illustrative annualized SOFR-like percentages; ACT/360 conversion is external.
	annualRate := [...]float64{5.31, 5.32, 5.31, 5.31, 5.32, 5.33, 5.35, 5.33, 5.05, 4.83, 4.60, 4.40}
	baseline = make([]float64, len(drift)*sessionsPerMonth)
	candidate = make([]float64, len(baseline))
	funding = make([]float64, len(baseline))
	for month, level := range drift {
		for day, shock := range shocks {
			i := month*sessionsPerMonth + day
			gross := level + shock*volatility[month]
			baseline[i] = float64(gross-7) * basisPoint                                         // Higher-turnover execution cost: 7 bps per observation.
			candidate[i] = (float64(level-3) + float64(shock*volatility[month])/2) * basisPoint // Lower exposure and lower cost.
			days := 1.0
			if i%5 == 4 {
				days = 3
			} // Explicit stylized weekend funding; no calendar inferred from K.
			funding[i] = annualRate[month] / 100 * days / 360 // Simple ACT/360 scenario accrual, not a compound index.
		}
	}
	return baseline, candidate, funding
}

// monthlyFund is an illustrative manager's twelve completed net return observations.
// A short history is intentionally kept short rather than silently padded.
type monthlyFund struct {
	name       string
	netBPS     []int
	startMonth int  // Zero-based index into the admitted 2025 monthly ledger.
	control    bool // Explicit full-year benchmark control; never inferred from its name.
}

// monthlyFundingProxy converts historical 2025 FEDFUNDS monthly average annual
// percentage quotes into a documented simple monthly accrual proxy. Source:
// https://fred.stlouisfed.org/data/FEDFUNDS (Federal Reserve Board, H.15).
// These are not directly investable cash returns or a compounded overnight index.
func monthlyFundingProxy() []float64 {
	rates := [...]float64{4.33, 4.33, 4.33, 4.33, 4.33, 4.33, 4.33, 4.33, 4.22, 4.09, 3.88, 3.72}
	days := [...]int{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31}
	funding := make([]float64, len(rates))
	for i, rate := range rates {
		funding[i] = rate / 100 * float64(days[i]) / 360
	}
	return funding
}

// monthlyFundFixture supplies distinct synthetic net-of-fee manager histories.
// Eight complete strategies, a cash-equivalent control and a late launch form
// the committee's ten-row report; only complete defined scores are ranked.
func monthlyFundFixture() []monthlyFund {
	return []monthlyFund{
		{name: "Global equity", netBPS: []int{170, -95, 240, -180, 315, 108, 210, 85, -260, 185, 120, 195}},
		{name: "Market neutral", netBPS: []int{82, 45, 76, 62, -28, 90, 65, 48, 110, -15, 85, 73}},
		{name: "Trend following", netBPS: []int{120, -210, 350, 180, -130, 90, 410, -180, 260, 140, -220, 290}},
		{name: "Short duration", netBPS: []int{51, 42, 48, 40, 57, 38, 51, 44, 37, 56, 48, 49}},
		{name: "Credit carry", netBPS: []int{85, 64, 78, -140, 115, 92, 73, 80, -170, 103, 75, 91}},
		{name: "Managed futures", netBPS: []int{-70, 230, -120, 310, 80, -160, 240, 115, -85, 210, 145, -90}},
		{name: "Defensive equity", netBPS: []int{110, -35, 145, -65, 165, 72, 95, 54, -105, 100, 83, 112}},
		{name: "High turnover", netBPS: []int{32, -72, 45, -45, 51, -30, 30, -60, 22, -45, 32, -15}},
		{name: "Cash control", control: true},                    // Equal to funding, so exact excess is constant zero.
		{name: "Late launch", netBPS: []int{95}, startMonth: 11}, // Only December; compute undefined but exclude from common-horizon ranking.
	}
}

// matchedMonthlyPairs converts a fixed ledger row and aligns it by its explicit
// origin, not by the number of observations. Reject impossible fixture shapes.
// Returns a fresh return vector and a read-only view of the admitted funding.
func matchedMonthlyPairs(fund monthlyFund, funding []float64) ([]float64, []float64, error) {
	if fund.startMonth < 0 || fund.startMonth > len(funding) {
		return nil, nil, fmt.Errorf("invalid month origin for %s", fund.name)
	}
	if fund.control {
		if fund.startMonth != 0 || len(fund.netBPS) != 0 {
			return nil, nil, fmt.Errorf("invalid benchmark control %s", fund.name)
		}
		return append([]float64(nil), funding...), funding, nil
	}
	if len(fund.netBPS) > len(funding)-fund.startMonth {
		return nil, nil, fmt.Errorf("invalid horizon for %s", fund.name)
	}
	returns := make([]float64, len(fund.netBPS))
	for i, bps := range fund.netBPS {
		returns[i] = float64(bps) * basisPoint
	}
	return returns, funding[fund.startMonth : fund.startMonth+len(returns)], nil
}
