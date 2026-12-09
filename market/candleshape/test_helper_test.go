// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test defines typed assertions, exact references and deterministic fixtures.
// This file centralizes test-only helpers without exposing production internals.
// AI-Hints: compare ratio bits, including the sign of zero; do not use an epsilon for rounding tests.

package candleshape_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"math/rand"
	"sort"
	"testing"

	"github.com/lvlath/go/market/candleshape"
)

// mustErrorIs classifies failure through errors.Is rather than diagnostic text.
// Inputs: test owner, actual error and expected sentinel (nil is a successful result).
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error = %v, want errors.Is(_, %v)", err, target)
	}
}

// mustEqualShape compares the complete value artifact, including signed-zero representation.
// Inputs: test owner and two Shape values; O(1) work, no reflection.
func mustEqualShape(t *testing.T, got, want candleshape.Shape) {
	t.Helper()
	if math.Float64bits(got.Body) != math.Float64bits(want.Body) ||
		math.Float64bits(got.Upper) != math.Float64bits(want.Upper) ||
		math.Float64bits(got.Lower) != math.Float64bits(want.Lower) ||
		got.Direction != want.Direction || got.Valid != want.Valid || got.Defined != want.Defined {
		t.Fatalf("shape = %+v [bits %016x %016x %016x], want %+v [bits %016x %016x %016x]",
			got, math.Float64bits(got.Body), math.Float64bits(got.Upper), math.Float64bits(got.Lower),
			want, math.Float64bits(want.Body), math.Float64bits(want.Upper), math.Float64bits(want.Lower))
	}
}

// mustDescribe runs the public scalar facade and fails the owner test on unexpected rejection.
// Returns the admitted Shape; it does not provide a mathematical oracle.
func mustDescribe(t *testing.T, b candleshape.Bar) candleshape.Shape {
	t.Helper()
	s, err := candleshape.Describe(b)
	if err != nil {
		t.Fatalf("Describe(%+v): %v", b, err)
	}
	return s
}

// mustSeries runs the row facade and verifies the original index-grid size.
// Returns a complete detached non-nil slice or fails in the calling test goroutine.
func mustSeries(t *testing.T, bars []candleshape.Bar, mask []bool) []candleshape.Shape {
	t.Helper()
	s, err := candleshape.Series(context.Background(), bars, mask)
	if err != nil || s == nil || len(s) != len(bars) {
		t.Fatalf("Series: len=%d nil=%t err=%v, want len=%d non-nil success", len(s), s == nil, err, len(bars))
	}
	return s
}

// mustEqualSeries compares both slice nilness and every ordered shape.
// O(n) work; preserves the distinction between missing rows and absent artifacts.
func mustEqualSeries(t *testing.T, got, want []candleshape.Shape) {
	t.Helper()
	if len(got) != len(want) || (got == nil) != (want == nil) {
		t.Fatalf("series shape mismatch: got len=%d nil=%t, want len=%d nil=%t", len(got), got == nil, len(want), want == nil)
	}
	for i := range want {
		mustEqualShape(t, got[i], want[i])
	}
}

// shape constructs a measurable expected value without consulting the implementation.
func shape(body, upper, lower float64, direction int8) candleshape.Shape {
	return candleshape.Shape{Body: body, Upper: upper, Lower: lower, Direction: direction, Valid: true, Defined: true}
}

// orderedBar turns arbitrary finite prices into valid geometry without losing original bits.
func orderedBar(prices [4]float64, bearish bool) (candleshape.Bar, bool) {
	for _, price := range prices {
		if math.IsNaN(price) || math.IsInf(price, 0) {
			return candleshape.Bar{}, false
		}
	}
	sort.Float64s(prices[:])
	b := candleshape.Bar{Low: prices[0], Open: prices[1], Close: prices[2], High: prices[3]}
	if bearish {
		b.Open, b.Close = b.Close, b.Open
	}
	return b, true
}

// randomBars covers the full exponent and significand range, not just a narrow decimal grid.
func randomBars(n int) []candleshape.Bar {
	const seed = 4315 // Stable fixture identity across runs.
	rng := rand.New(rand.NewSource(seed))
	out := make([]candleshape.Bar, 0, n)
	for len(out) < n {
		var p [4]float64
		for i := range p {
			p[i] = math.Float64frombits(rng.Uint64())
		}
		if b, ok := orderedBar(p, len(out)%2 != 0); ok {
			out = append(out, b)
		}
	}
	return out
}

// pollContext deterministically cancels at an Err checkpoint; it uses a real
// cancellable context so Done and Err agree. Each instance has one test owner.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

// Err increments the logical checkpoint counter before reading the real context error.
// At the selected checkpoint it cancels the underlying context, so Done and Err agree.
// Complexity: O(1) work per poll; this test context has exactly one owner.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// newPollContext creates a single-owner logical cancellation trigger.
// The caller releases cancel after the test; the checkpoint counter is intentionally not shared.
func newPollContext(at int) *pollContext {
	ctx, cancel := context.WithCancel(context.Background())
	return &pollContext{Context: ctx, cancel: cancel, at: at}
}

// ratOracle evaluates exact differences and quotients with independent rational arithmetic.
// Only finite, geometrically admitted bars are passed to this test reference.
func ratOracle(b candleshape.Bar) candleshape.Shape {
	// Flat bars have no rational denominator; this is a successful undefined observation.
	if b.High == b.Low {
		return candleshape.Shape{Valid: true}
	}
	// SetFloat64 represents each admitted input as its exact rational, including subnormals.
	o, h, l, c := new(big.Rat).SetFloat64(b.Open), new(big.Rat).SetFloat64(b.High), new(big.Rat).SetFloat64(b.Low), new(big.Rat).SetFloat64(b.Close)
	var dir int8
	switch c.Cmp(o) {
	case -1:
		dir = -1
	case 1:
		dir = 1
	}
	a, z := o, c
	if dir < 0 {
		a, z = c, o
	}
	// The denominator is exact, even when a binary64 subtraction would overflow.
	d := new(big.Rat).Sub(h, l)
	ratio := func(x, y *big.Rat) float64 {
		// Float64 rounds the exact quotient once; the exactness flag is not an error.
		v, _ := new(big.Rat).Quo(new(big.Rat).Sub(x, y), d).Float64()
		return v
	}
	return shape(ratio(z, a), ratio(h, z), ratio(a, l), dir)
}

// priceColumns converts test data to four independent arrays without changing any price bits.
// The production column facade must match row-wise output without using this conversion.
func priceColumns(bars []candleshape.Bar) (open, high, low, closePrices []float64) {
	open, high, low, closePrices = make([]float64, len(bars)), make([]float64, len(bars)), make([]float64, len(bars)), make([]float64, len(bars))
	for i, b := range bars {
		open[i], high[i], low[i], closePrices[i] = b.Open, b.High, b.Low, b.Close
	}
	return open, high, low, closePrices
}

// mustEqualFloatBits detects even signed-zero and NaN-payload changes in source columns.
func mustEqualFloatBits(t *testing.T, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length=%d want=%d", len(got), len(want))
	}
	for i, v := range want {
		if math.Float64bits(got[i]) != math.Float64bits(v) {
			t.Fatalf("slot %d bits=%016x want=%016x", i, math.Float64bits(got[i]), math.Float64bits(v))
		}
	}
}
