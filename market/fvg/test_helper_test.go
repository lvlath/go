// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test centralizes finite fixtures, exact oracles and cancellation helpers.
// All numerical assertions go through the public fvg API.
package fvg_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"math/rand"
	"testing"
	"time"

	"github.com/lvlath/go/market/fvg"
)

// equal checks non-nil success, ordering, every scalar field and exact endpoint bits.
func equal(t *testing.T, got, want []fvg.Gap) {
	t.Helper()
	if got == nil || len(got) != len(want) {
		t.Fatalf("got %v, want %v (non-nil)", got, want)
	}
	for i, g := range got {
		w := want[i]
		if g != w || math.Float64bits(g.Lower) != math.Float64bits(w.Lower) || math.Float64bits(g.Upper) != math.Float64bits(w.Upper) {
			t.Fatalf("event %d: got %+v want %+v", i, g, w)
		}
	}
}

// detect runs the canonical facade and fails before consuming an unsuccessful result.
func detect(t *testing.T, h, l []float64, w float64) []fvg.Gap {
	t.Helper()
	g, e := fvg.Detect(context.Background(), h, l, fvg.Options{MinimumWidth: w})
	if e != nil {
		t.Fatal(e)
	}
	return g
}

// oracle independently checks both directions using exact rational differences.
// No production classification or rounded-width comparison is reused.
func oracle(h, l []float64, w float64) []fvg.Gap {
	out := make([]fvg.Gap, 0)
	threshold := new(big.Rat).SetFloat64(w)
	for i := 2; i < len(h); i++ {
		for _, g := range []fvg.Gap{{First: i - 2, Middle: i - 1, ConfirmedAt: i, Lower: h[i-2], Upper: l[i], Direction: fvg.Bullish}, {First: i - 2, Middle: i - 1, ConfirmedAt: i, Lower: h[i], Upper: l[i-2], Direction: fvg.Bearish}} {
			a, b := new(big.Rat).SetFloat64(g.Upper), new(big.Rat).SetFloat64(g.Lower)
			a.Sub(a, b)
			if a.Sign() > 0 && a.Cmp(threshold) >= 0 {
				out = append(out, g)
			}
		}
	}
	return out
}

// finiteBits maps nonfinite bit patterns to zero for finite-domain arithmetic tests.
// Dedicated validation tests cover rejection of the original nonfinite values.
func finiteBits(bits uint64) float64 {
	v := math.Float64frombits(bits)
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

// pollContext deterministically cancels at an Err poll, avoiding timer races.
type pollContext struct {
	context.Context
	remaining int
	cancel    context.CancelFunc
}

// Err triggers the real underlying context cancellation at one deterministic poll.
// This test context is owned by one invocation, not shared across goroutines.
func (c *pollContext) Err() error {
	c.remaining--
	if c.remaining == 0 {
		c.cancel()
	}
	return c.Context.Err()
}

// cancelAtPoll makes interruption reproducible without sleeping or racing a timer.
func cancelAtPoll(poll int) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	return &pollContext{Context: ctx, remaining: poll, cancel: cancel}, cancel
}

// mustSucceed stops the current test before dereferencing a failed result.
func mustSucceed(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// mustErrorIs classifies failures by sentinel identity rather than diagnostic text.
func mustErrorIs(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("got error %v, want %v", err, want)
	}
}

// directionalFacade pairs a public projection with its independently expected direction.
type directionalFacade struct {
	direction fvg.Direction
	detect    func(context.Context, []float64, []float64, fvg.Options) ([]fvg.Gap, error)
}

// directionalFacades lists all directional entry points without introducing test-only exports.
func directionalFacades() []directionalFacade {
	return []directionalFacade{{fvg.Bullish, fvg.DetectBullish}, {fvg.Bearish, fvg.DetectBearish}}
}

// directionOracle builds the expected stable subsequence from the rational oracle's events.
func directionOracle(events []fvg.Gap, direction fvg.Direction) []fvg.Gap {
	out := make([]fvg.Gap, 0)
	for _, event := range events {
		if event.Direction == direction {
			out = append(out, event)
		}
	}
	return out
}

// densePrices builds strictly increasing, exactly represented point ranges for cancellation and benchmarks.
func densePrices(n int) []float64 {
	p := make([]float64, n)
	for i := range p {
		p[i] = float64(i)
	}
	return p
}

// invalidHistory describes one intentionally invalid invocation and its highest-priority error.
type invalidHistory struct {
	name      string
	ctx       context.Context
	high, low []float64
	width     float64
	want      error
}

// invalidHistories creates a shared error grid with deliberate category collisions.
// All contexts are either active or deterministically canceled/expired before the call.
func invalidHistories(t *testing.T) []invalidHistory {
	t.Helper()
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	t.Cleanup(stop)
	return []invalidHistory{
		{"nil-context", nil, nil, nil, -1, fvg.ErrNilContext},
		{"canceled", canceled, nil, []float64{1}, -1, context.Canceled},
		{"deadline", expired, nil, nil, 0, context.DeadlineExceeded},
		{"negative", ctx, nil, []float64{1}, -1, fvg.ErrInvalidOption},
		{"nan-option", ctx, nil, nil, math.NaN(), fvg.ErrInvalidOption},
		{"positive-inf-option", ctx, nil, nil, math.Inf(1), fvg.ErrInvalidOption},
		{"negative-inf-option", ctx, nil, nil, math.Inf(-1), fvg.ErrInvalidOption},
		{"shape-before-nil", ctx, nil, []float64{1}, 0, fvg.ErrShape},
		{"shape-non-nil", ctx, []float64{1}, []float64{}, 0, fvg.ErrShape},
		{"nil-high", ctx, nil, []float64{}, 0, fvg.ErrNilInput},
		{"nil-low", ctx, []float64{}, nil, 0, fvg.ErrNilInput},
		{"both-nil", ctx, nil, nil, 0, fvg.ErrNilInput},
		{"high-nan", ctx, []float64{math.NaN()}, []float64{0}, 0, fvg.ErrNonFinite},
		{"high-negative-inf", ctx, []float64{math.Inf(-1)}, []float64{0}, 0, fvg.ErrNonFinite},
		{"low-nan", ctx, []float64{0}, []float64{math.NaN()}, 0, fvg.ErrNonFinite},
		{"low-positive-inf", ctx, []float64{0}, []float64{math.Inf(1)}, 0, fvg.ErrNonFinite},
		{"low-negative-inf", ctx, []float64{0}, []float64{math.Inf(-1)}, 0, fvg.ErrNonFinite},
		{"middle-inf", ctx, []float64{0, math.Inf(1), 2}, []float64{0, 0, 2}, 0, fvg.ErrNonFinite},
		{"bar", ctx, []float64{0}, []float64{1}, 0, fvg.ErrBar},
		{"short-second-bar", ctx, []float64{1, 0}, []float64{0, 1}, 0, fvg.ErrBar},
		{"middle-invalid", ctx, []float64{10, 0, 14}, []float64{8, 1, 12}, 0, fvg.ErrBar},
		{"finite-before-geometry", ctx, []float64{0, math.NaN()}, []float64{1, 0}, 0, fvg.ErrNonFinite},
		{"invalid-suffix", ctx, []float64{10, 13, 14, math.NaN()}, []float64{8, 9, 12, 0}, 0, fvg.ErrNonFinite},
		{"invalid-suffix-geometry", ctx, []float64{10, 13, 14, 0}, []float64{8, 9, 12, 1}, 0, fvg.ErrBar},
	}
}

// assertOracle checks the public detector against exact arithmetic on original endpoint bits.
func assertOracle(t *testing.T, high, low []float64, threshold float64) {
	t.Helper()
	equal(t, detect(t, high, low, threshold), oracle(high, low, threshold))
}

// randomRanges builds finite candle pairs using a caller-owned deterministic random stream.
func randomRanges(r *rand.Rand, n int) ([]float64, []float64) {
	high, low := make([]float64, n), make([]float64, n)
	for i := range high {
		a, b := finiteBits(r.Uint64()), finiteBits(r.Uint64())
		high[i], low[i] = max(a, b), min(a, b)
	}
	return high, low
}

// rangesFromBits maps successive bit pairs to valid finite candle extrema for fuzzing.
func rangesFromBits(bits ...uint64) ([]float64, []float64) {
	high, low := make([]float64, len(bits)/2), make([]float64, len(bits)/2)
	for i := range high {
		a, b := finiteBits(bits[2*i]), finiteBits(bits[2*i+1])
		high[i], low[i] = max(a, b), min(a, b)
	}
	return high, low
}

// neighboringThresholds builds adversarial finite thresholds around rounded positive width.
// The rational oracle still decides acceptance; this helper merely targets the equality branch.
func neighboringThresholds(lower, upper float64) []float64 {
	if upper <= lower {
		return []float64{0, math.SmallestNonzeroFloat64}
	}
	width := float64(upper - lower)
	if math.IsInf(width, 1) {
		return []float64{math.Nextafter(math.MaxFloat64, 0), math.MaxFloat64}
	}
	thresholds := []float64{math.Nextafter(width, 0), width}
	next := math.Nextafter(width, math.Inf(1))
	if !math.IsInf(next, 1) {
		thresholds = append(thresholds, next)
	}
	return thresholds
}

const (
	benchmarkNone     = "none"
	benchmarkDense    = "dense"
	benchmarkBoundary = "boundary"
)

// benchmarkPrices builds a fixed numerical regime and its analytical output count.
// The boundary pattern alternates two point ranges with exact width 1-2^-54, so all candidates fail threshold one.
func benchmarkPrices(n int, regime string) ([]float64, fvg.Options, int) {
	if regime == benchmarkDense {
		return densePrices(n), fvg.Options{}, max(0, n-2)
	}
	p := make([]float64, n)
	if regime == benchmarkBoundary {
		for i := range p {
			if i%4 < 2 {
				p[i] = math.Ldexp(1, -54)
			} else {
				p[i] = 1
			}
		}
		return p, fvg.Options{MinimumWidth: 1}, 0
	}
	return p, fvg.Options{}, 0
}

// mixedBenchmarkPrices produces increasing even-index prices and decreasing odd-index prices.
// For even n, every index from two confirms a gap and both directions occur equally often.
func mixedBenchmarkPrices(n int) []float64 {
	p := make([]float64, n)
	for i := range p {
		// Even and odd subseries run in opposite directions, giving one event of each direction per pair.
		if i%2 == 0 {
			p[i] = float64(i)
		} else {
			p[i] = -float64(i)
		}
	}
	return p
}
