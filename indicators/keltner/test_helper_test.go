// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test shares deterministic fixtures, bitwise assertions and rational oracles.
// Helpers use only public APIs, exact rational arithmetic and explicit structural comparisons.
package keltner_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// fixture creates aligned, nonconstant synthetic candles with occasional close gaps.
// All prices are exact dyadic values; setup takes O(n) time and space.
func fixture(n int) (h, l, c []float64) {
	h, l, c = make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range c {
		c[i] = 100 + float64(i%31-15)/4 + float64(i/31%7) // Sawtooth trend and periodic level shift.
		h[i] = c[i] + 1                                   // Preserve asymmetric intrabar range.
		l[i] = c[i] - 0.5
	}
	return h, l, c
}

// options builds the common explicit two-ATR test policy without hidden periods.
// Complexity: O(1) time and space; each test supplies its seed and horizons.
func options(p, q int, seed ema.Seed) keltner.Options {
	return keltner.Options{MeanPeriod: p, ATRPeriod: q, Multiplier: 2, Seed: seed}
}

// mustCompute runs the public facade and requires a complete aligned result.
// Complexity: O(n) calculation, plus O(1) structural checks.
func mustCompute(t *testing.T, h, l, c []float64, o keltner.Options) *keltner.Result {
	t.Helper()
	r, err := keltner.Compute(context.Background(), h, l, c, o)
	if err != nil {
		t.Fatalf("Compute: %v", err)
	}
	checkShape(t, r, len(c)) // Require ownership-compatible output shape on every successful call.
	return r
}

// mustError checks the sentinel identity and the atomic batch-failure law.
// Complexity: O(1) for the fixed-depth error chains of this package.
func mustError(t *testing.T, r *keltner.Result, err, want error) {
	t.Helper()
	if r != nil || !errors.Is(err, want) {
		t.Fatalf("expected nil result and %v, got %v / %v", want, r, err)
	}
}

// checkShape distinguishes nil output, nil slices and unequal channel lengths.
// Complexity: O(1) time and space, including empty histories.
func checkShape(t *testing.T, r *keltner.Result, n int) {
	t.Helper()
	if r.IsNil() {
		t.Fatal("unexpected nil Result")
	}
	if r.Middle == nil || r.Upper == nil || r.Lower == nil || r.Valid == nil {
		t.Fatal("successful result contains nil channel")
	}
	if len(r.Middle) != n || len(r.Upper) != n || len(r.Lower) != n || len(r.Valid) != n {
		t.Fatalf("shape: middle=%d upper=%d lower=%d valid=%d want=%d", len(r.Middle), len(r.Upper), len(r.Lower), len(r.Valid), n)
	}
}

// equalFloat compares represented binary64 bits, including the sign of zero.
// It intentionally uses no absolute or relative tolerance. Complexity: O(1).
func equalFloat(t *testing.T, i int, channel string, got, want float64) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s[%d]: got %.17g (%x), want %.17g (%x)", channel, i, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// checkRow asserts the shared mask and all three numerical channels at one index.
// Unavailable rows are checked against positive zero, not merely numeric equality.
func checkRow(t *testing.T, r *keltner.Result, i int, valid bool, m, u, l float64) {
	t.Helper()
	if r.Valid[i] != valid {
		t.Fatalf("valid[%d]=%v want %v", i, r.Valid[i], valid)
	}
	equalFloat(t, i, "middle", r.Middle[i], m)
	equalFloat(t, i, "upper", r.Upper[i], u)
	equalFloat(t, i, "lower", r.Lower[i], l)
}

// checkEqual checks a complete successful artifact against another independent result.
// Complexity: O(n) time and O(1) additional space; there is no reflection.
func checkEqual(t *testing.T, got, want *keltner.Result) {
	t.Helper()
	checkShape(t, want, len(want.Valid))
	checkShape(t, got, len(want.Valid))
	for i, valid := range want.Valid {
		checkRow(t, got, i, valid, want.Middle[i], want.Upper[i], want.Lower[i])
	}
}

// countingContext permits deterministic cancellation without sleeps or worker races.
// It embeds a real context so Done and Err agree once cancellation occurs.
// It is single-owner, matching the synchronous Compute pipeline under test.
type countingContext struct {
	context.Context                    // Real cancellation state and deadline implementation.
	cancel          context.CancelFunc // Cancels the embedded context at the selected checkpoint.
	calls, limit    int                // Monotone observed count; zero limit only records calls.
}

// Err counts one poll and triggers a genuine cancellation at the configured index.
// Complexity: O(1) per poll; no clock, scheduling assumption or goroutine is needed.
func (c *countingContext) Err() error {
	c.calls++
	if c.calls == c.limit {
		c.cancel()
	}
	return c.Context.Err() // Preserve the standard context error identity.
}

// rational converts a finite float64 into its exact represented rational value.
// Callers must establish finiteness first; this is test-only arithmetic.
func rational(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }

// integer represents an exact integer recurrence weight without floating conversion.
func integer(x int) *big.Rat { return new(big.Rat).SetInt64(int64(x)) }

// rounded converts an exact rational to nearest-even binary64, including signed underflow.
// It supplies an independent reference for FMA and dependency roundings.
func rounded(x *big.Rat) float64 { v, _ := x.Float64(); return v }

// exactMean computes a rational sum and rounds only after dividing by its count.
// The seed prefix is nonempty; the result uses the dependency's positive-zero policy.
func exactMean(x []float64) float64 {
	s := new(big.Rat)
	for _, v := range x {
		s.Add(s, rational(v))
	}
	return canonicalTestZero(rounded(s.Quo(s, integer(len(x)))))
}

// affine models one exact weighted recurrence followed by one binary64 rounding.
// The previous argument is the previously published value, never an unrounded state.
func affine(prev, x float64, oldWeight, newWeight, den int) float64 {
	a := new(big.Rat).Mul(rational(prev), integer(oldWeight))
	b := new(big.Rat).Mul(rational(x), integer(newWeight))
	return canonicalTestZero(rounded(a.Quo(a.Add(a, b), integer(den))))
}

// canonicalTestZero mirrors the documented public dependency zero representation.
// Band rounding itself is not canonicalized: a valid negative underflow may be -0.
func canonicalTestZero(x float64) float64 {
	if x == 0 {
		return 0
	}
	return x
}

// oracleTR compares the three exact rational True Range candidates independently.
// The first bar has no preceding close; rounding occurs only after maximum selection.
func oracleTR(h, l, c []float64, i int) float64 {
	r := new(big.Rat).Sub(rational(h[i]), rational(l[i]))
	if i > 0 {
		for _, x := range []float64{h[i], l[i]} {
			v := new(big.Rat).Sub(rational(x), rational(c[i-1]))
			v.Abs(v)
			if v.Cmp(r) > 0 {
				r = v
			}
		}
	}
	return rounded(r)
}

// oracleExpected evaluates the independent mathematical contract for admitted options and candles.
//
// Implementation:
//   - Stage 1: Calculate every required TR by rational maximum; reject any overflowing TR.
//   - Stage 2: Calculate independently rounded EMA and Wilder seed/recurrence steps.
//   - Stage 3: Intersect readiness and round both exact rational band expressions.
//
// Behavior highlights:
//   - No calls to EMA, ATR, FMA or any private production helper.
//   - Dependencies canonicalize zeros; band rounding preserves signed underflow.
//
// Returns: a complete reference artifact or ErrOverflow; inputs are already admitted.
// Complexity: O(n) rational operations and O(n) output/TR storage, with operand sizes
// bounded by the binary64 domain and the machine-int period width.
// AI-Hints: do not retain unrounded recurrence states or use a rounded width.
func oracleExpected(h, l, c []float64, o keltner.Options) (*keltner.Result, error) {
	n := len(c)
	tr := make([]float64, n)
	for i := range c {
		tr[i] = oracleTR(h, l, c, i)
		if math.IsInf(tr[i], 0) {
			return nil, keltner.ErrOverflow
		}
	}
	r := &keltner.Result{Middle: make([]float64, n), Upper: make([]float64, n), Lower: make([]float64, n), Valid: make([]bool, n)}
	var m, a float64
	ready := o.MeanPeriod - 1
	if o.Seed == ema.SeedFirst {
		ready = 0
	}
	for i, x := range c {
		switch {
		case i == ready && o.Seed == ema.SeedFirst:
			m = canonicalTestZero(x)
		case i == ready:
			m = exactMean(c[:i+1])
		case i > ready:
			m = affine(m, x, o.MeanPeriod-1, 2, o.MeanPeriod+1)
		}
		if i == o.ATRPeriod-1 {
			a = exactMean(tr[:i+1])
		} else if i >= o.ATRPeriod {
			a = affine(a, tr[i], o.ATRPeriod-1, 1, o.ATRPeriod)
		}
		if i < ready || i < o.ATRPeriod-1 {
			continue
		}
		width := new(big.Rat).Mul(rational(o.Multiplier), rational(a)) // Do not round this product.
		u := rounded(new(big.Rat).Add(rational(m), width))
		d := rounded(new(big.Rat).Sub(rational(m), width))
		if math.IsInf(u, 0) || math.IsInf(d, 0) {
			return nil, keltner.ErrOverflow
		}
		r.Middle[i], r.Upper[i], r.Lower[i], r.Valid[i] = m, u, d, true
	}
	return r, nil
}

// oracle compares the public result bitwise with an independently calculated artifact.
// Both successful and overflowing arithmetic histories are meaningful test cases.
func oracle(t *testing.T, h, l, c []float64, o keltner.Options) {
	t.Helper()
	want, werr := oracleExpected(h, l, c, o)
	got, err := keltner.Compute(context.Background(), h, l, c, o)
	if werr != nil {
		mustError(t, got, err, werr)
		return
	}
	if err != nil {
		t.Fatalf("unexpected Compute failure: %v", err)
	}
	checkEqual(t, got, want)
}

// finiteTest identifies the reference admission domain without calling production helpers.
func finiteTest(v float64) bool { return v >= -math.MaxFloat64 && v <= math.MaxFloat64 }

// admissionForFuzz classifies the fixed two-candle fuzz fixture before rational conversion.
// The fuzz signature always constructs three non-nil, equally sized slices.
func admissionForFuzz(h, l, c []float64, o keltner.Options) error {
	if o.MeanPeriod <= 0 || o.MeanPeriod == math.MaxInt || o.ATRPeriod <= 0 || !(o.Multiplier > 0 && finiteTest(o.Multiplier)) || (o.Seed != ema.SeedFirst && o.Seed != ema.SeedSMA) {
		return keltner.ErrInvalidOption
	}
	for i := range c {
		if !finiteTest(h[i]) || !finiteTest(l[i]) || !finiteTest(c[i]) {
			return keltner.ErrNonFinite
		}
	}
	for i := range c {
		if !(l[i] <= c[i] && c[i] <= h[i]) {
			return keltner.ErrBar
		}
	}
	return nil
}

// facadeCase binds one public facade to its independently specified canonical options.
// The closure captures only scalar values and never retains history or result storage.
type facadeCase struct {
	name string          // Stable subtest label.
	opts keltner.Options // Explicit policy expected from the wrapper.
	call func(context.Context, []float64, []float64, []float64) (*keltner.Result, error)
}

// facadeCases describes the supported convenience routes and their exact options.
// The test-owned constants deliberately do not import private preset declarations.
func facadeCases() []facadeCase {
	return []facadeCase{
		{"sma", keltner.Options{MeanPeriod: 7, ATRPeriod: 3, Multiplier: 1.25, Seed: ema.SeedSMA}, func(ctx context.Context, h, l, c []float64) (*keltner.Result, error) {
			return keltner.ComputeSMA(ctx, h, l, c, 7, 3, 1.25)
		}},
		{"first", keltner.Options{MeanPeriod: 11, ATRPeriod: 5, Multiplier: 0.75, Seed: ema.SeedFirst}, func(ctx context.Context, h, l, c []float64) (*keltner.Result, error) {
			return keltner.ComputeFirst(ctx, h, l, c, 11, 5, 0.75)
		}},
		{"classic", keltner.Options{MeanPeriod: 20, ATRPeriod: 10, Multiplier: 2, Seed: ema.SeedSMA}, keltner.ComputeClassic},
	}
}
