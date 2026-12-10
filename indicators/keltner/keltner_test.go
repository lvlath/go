// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test exercises the exported batch contract without private test hooks.
// This file protects golden values, admission precedence, cancellation and ownership.
package keltner_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/indicators/atr"
	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// TestKeltner_Golden anchors exact seed arithmetic, a price gap and a subsequent Wilder update.
// It checks all three rows bitwise, including the jointly unavailable first row.
func TestKeltner_Golden(t *testing.T) {
	r := mustCompute(t, []float64{10, 13, 12}, []float64{8, 11, 10}, []float64{9, 12, 11}, options(2, 2, ema.SeedSMA))
	checkRow(t, r, 0, false, 0, 0, 0)
	checkRow(t, r, 1, true, 10.5, 16.5, 4.5)
	m := 65.0 / 6.0
	checkRow(t, r, 2, true, m, m+5, m-5)
}

// TestKeltner_DifferentWarmups proves a first-close EMA cannot leak before ATR readiness.
// The four-bar ATR gate dominates the two-bar EMA policy.
func TestKeltner_DifferentWarmups(t *testing.T) {
	h, l, c := fixture(12)
	r := mustCompute(t, h, l, c, options(2, 4, ema.SeedFirst))
	for i, v := range r.Valid {
		if i < 3 {
			checkRow(t, r, i, false, 0, 0, 0)
		} else if !v {
			t.Fatalf("missing row %d", i)
		}
	}
}

// TestKeltner_SMAWarmupLag checks the inverse readiness order with a slower SMA seed.
// The fast ATR must not publish a band until the centerline exists.
func TestKeltner_SMAWarmupLag(t *testing.T) {
	h, l, c := fixture(12)
	r := mustCompute(t, h, l, c, options(5, 2, ema.SeedSMA))
	for i, v := range r.Valid {
		if i < 4 {
			checkRow(t, r, i, false, 0, 0, 0)
		} else if !v {
			t.Fatalf("missing row %d", i)
		}
	}
}

// TestKeltner_FlatSeries separates valid zero width and signed centers from absent measurements.
// Identical point candles must produce exactly equal bands after warmup.
func TestKeltner_FlatSeries(t *testing.T) {
	for _, x := range []float64{5, -5, 0} {
		c := []float64{x, x, x}
		r := mustCompute(t, c, c, c, options(2, 2, ema.SeedSMA))
		checkRow(t, r, 0, false, 0, 0, 0)
		for i := 1; i < 3; i++ {
			checkRow(t, r, i, true, x, x, x)
		}
	}
}

// TestKeltner_OptionAndBarErrors exercises explicit admission classes and the whole-history finite pass.
// All failures must discard the result; malformed options beat malformed histories.
func TestKeltner_OptionAndBarErrors(t *testing.T) {
	h, l, c := fixture(3)
	o := options(2, 2, ema.SeedSMA)
	ctx := context.Background()
	// Invalid configuration must win over shape, even on an entirely empty history.
	for _, tc := range []struct {
		name string
		opts keltner.Options
	}{
		{"zero-options", keltner.Options{}},
		{"negative-mean", options(-1, 1, ema.SeedSMA)},
		{"mean-weight-overflow", options(math.MaxInt, 1, ema.SeedSMA)},
		{"zero-atr-period", options(1, 0, ema.SeedSMA)},
		{"unknown-seed", options(1, 1, ema.Seed(255))},
		{"NaN-multiplier", keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: math.NaN()}},
		{"positive-infinite-multiplier", keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: math.Inf(1)}},
		{"negative-infinite-multiplier", keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: math.Inf(-1)}},
		{"negative-multiplier", keltner.Options{MeanPeriod: 1, ATRPeriod: 1, Multiplier: -1}},
		{"zero-multiplier", keltner.Options{MeanPeriod: 1, ATRPeriod: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := keltner.Compute(ctx, nil, nil, nil, tc.opts)
			mustError(t, r, err, keltner.ErrInvalidOption)
			r, err = keltner.Compute(ctx, h, nil, c, tc.opts)
			mustError(t, r, err, keltner.ErrInvalidOption)
		})
	}
	// Each category has an explicit witness; non-finiteness takes precedence over geometry.
	for _, tc := range []struct {
		name    string
		h, l, c []float64
		want    error
	}{
		{"missing-high", nil, l, c, keltner.ErrNilInput},
		{"missing-low", h, nil, c, keltner.ErrNilInput},
		{"missing-close", h, l, nil, keltner.ErrNilInput},
		{"short-high", h[:1], l, c, keltner.ErrShape},
		{"short-low", h, l[:1], c, keltner.ErrShape},
		{"short-close", h, l, c[:1], keltner.ErrShape},
		{"empty-present", []float64{}, []float64{}, c, keltner.ErrShape},
		{"inverted-range", []float64{0}, []float64{1}, []float64{0}, keltner.ErrBar},
		{"close-above-high", []float64{2}, []float64{1}, []float64{3}, keltner.ErrBar},
		{"close-below-low", []float64{2}, []float64{1}, []float64{0}, keltner.ErrBar},
		{"nan-high", []float64{math.NaN()}, []float64{0}, []float64{0}, keltner.ErrNonFinite},
		{"negative-infinite-low", []float64{1}, []float64{math.Inf(-1)}, []float64{0}, keltner.ErrNonFinite},
		{"positive-infinite-close", []float64{1}, []float64{0}, []float64{math.Inf(1)}, keltner.ErrNonFinite},
		{"later-nan", []float64{0, math.NaN()}, []float64{1, 0}, []float64{0, 0}, keltner.ErrNonFinite},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := keltner.Compute(ctx, tc.h, tc.l, tc.c, o)
			mustError(t, r, err, tc.want)
		})
	}
	// A missing or canceled context has priority over even a zero-valued Options.
	var nilCtx context.Context
	r, err := keltner.Compute(nilCtx, nil, nil, nil, keltner.Options{})
	mustError(t, r, err, keltner.ErrNilContext)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	r, err = keltner.Compute(canceled, nil, nil, nil, keltner.Options{})
	mustError(t, r, err, context.Canceled)
}

// TestKeltner_EmptyAndHugePeriods checks successful empty output and non-period-sized allocation.
// Huge periods on a short input remain masked rather than causing a large allocation.
func TestKeltner_EmptyAndHugePeriods(t *testing.T) {
	r := mustCompute(t, nil, []float64{}, nil, options(1, 1, ema.SeedFirst))
	if r.Middle == nil || r.Upper == nil || r.Lower == nil || r.Valid == nil || len(r.Valid) != 0 {
		t.Fatal("empty contract")
	}
	h, l, c := fixture(4)
	r = mustCompute(t, h, l, c, options(math.MaxInt-1, math.MaxInt, ema.SeedSMA))
	for i := range c {
		checkRow(t, r, i, false, 0, 0, 0)
	}
}

// TestKeltner_Overflow distinguishes output-band overflow from required True Range overflow.
// Dependency overflow must preserve both sentinel identities, even while all rows are masked.
func TestKeltner_Overflow(t *testing.T) {
	ctx := context.Background()
	o := options(1, 1, ema.SeedFirst)
	m := math.MaxFloat64
	for _, tc := range []struct{ h, l, c float64 }{{m, 0, m}, {0, -m, -m}, {m, -m, 0}} {
		r, e := keltner.Compute(ctx, []float64{tc.h}, []float64{tc.l}, []float64{tc.c}, o)
		mustError(t, r, e, keltner.ErrOverflow)
		if tc.h == m && tc.l == -m && !errors.Is(e, atr.ErrOverflow) {
			t.Fatal("ATR cause lost")
		}
	}
	// A required TR still overflows even when the final mask would be false.
	r, e := keltner.Compute(ctx, []float64{m}, []float64{-m}, []float64{0}, options(2, 2, ema.SeedSMA))
	mustError(t, r, e, keltner.ErrOverflow)
	if !errors.Is(e, atr.ErrOverflow) {
		t.Fatal("masked required TR lost dependency identity")
	}
}

// TestKeltner_IndependenceAndMemoryIsolation mutates one published artifact and then the original candles.
// Separate invocations and previously returned results must retain their own values.
func TestKeltner_IndependenceAndMemoryIsolation(t *testing.T) {
	h, l, c := fixture(20)
	h0, l0, c0 := slices.Clone(h), slices.Clone(l), slices.Clone(c)
	o := options(3, 5, ema.SeedFirst)
	r := mustCompute(t, h, l, c, o)
	s := mustCompute(t, h, l, c, o)
	checkEqual(t, r, s) // Independent computations must start with equal bits.
	for i := range c {
		// Check that a successful calculation did not alter any candle channel.
		equalFloat(t, i, "input high", h[i], h0[i])
		equalFloat(t, i, "input low", l[i], l0[i])
		equalFloat(t, i, "input close", c[i], c0[i])
	}
	i := len(c) - 1
	// Mutate each channel separately and check siblings before the next mutation.
	m, u, d := s.Middle[i], s.Upper[i], s.Lower[i]
	r.Middle[i] = 999
	equalFloat(t, i, "independent upper", r.Upper[i], u)
	equalFloat(t, i, "independent lower", r.Lower[i], d)
	r.Upper[i] = 888
	equalFloat(t, i, "independent middle", r.Middle[i], 999)
	equalFloat(t, i, "independent lower", r.Lower[i], d)
	r.Lower[i] = 777
	equalFloat(t, i, "independent upper", r.Upper[i], 888)
	r.Valid[i] = false
	checkRow(t, s, i, true, m, u, d) // Mutation must not escape this artifact.
	checkEqual(t, mustCompute(t, h, l, c, o), s)
	for i := range c {
		h[i], l[i], c[i] = 0, 0, 0
	} // Replace every original input after publication.
	checkEqual(t, s, mustCompute(t, h0, l0, c0, o))
	checkRow(t, r, len(c)-1, false, 999, 888, 777) // Caller owns even intentionally changed fields.
}

// TestResult_IsNilInterface anchors the structural core.Nilable method contract without reflection.
// A typed nil pointer is nil, whereas an allocated zero-value Result is not.
func TestResult_IsNilInterface(t *testing.T) {
	var r *keltner.Result
	var n interface{ IsNil() bool } = r
	if !n.IsNil() {
		t.Fatal("typed nil")
	}
	n = &keltner.Result{}
	if n.IsNil() {
		t.Fatal("allocated result")
	}
	empty := mustCompute(t, nil, nil, nil, options(1, 1, ema.SeedSMA))
	n = empty
	if n.IsNil() {
		t.Fatal("allocated empty result reported nil")
	}
	warmup := mustCompute(t, []float64{0}, []float64{0}, []float64{0}, options(2, 2, ema.SeedSMA))
	n = warmup
	if n.IsNil() {
		t.Fatal("allocated masked result reported nil")
	}
	failed, err := keltner.Compute(nil, nil, nil, nil, keltner.Options{})
	mustError(t, failed, err, keltner.ErrNilContext)
	n = failed
	if !n.IsNil() {
		t.Fatal("typed nil result after failure not recognized")
	}
}

// TestKeltner_CancellationBetweenStages sweeps every context checkpoint observed in a successful execution.
// It includes validation, both dependencies, stage boundaries, assembly and publication.
func TestKeltner_CancellationBetweenStages(t *testing.T) {
	h, l, c := fixture(2050)
	o := options(3, 5, ema.SeedFirst)
	base, cancel := context.WithCancel(context.Background())
	defer cancel()
	probe := &countingContext{Context: base, cancel: cancel}
	if _, e := keltner.Compute(probe, h, l, c, o); e != nil {
		t.Fatal(e)
	}
	// Sweep every observed Err checkpoint, including dependency boundaries and assembly.
	for i := 1; i <= probe.calls; i++ {
		ctx, stop := context.WithCancel(context.Background())
		counted := &countingContext{Context: ctx, cancel: stop, limit: i}
		r, e := keltner.Compute(counted, h, l, c, o)
		stop()
		mustError(t, r, e, context.Canceled)
	}
}

// TestKeltner_Parity verifies public dependency composition at every aligned index.
// It is a wiring test; the rational oracle separately proves arithmetic correctness.
func TestKeltner_Parity(t *testing.T) {
	h, l, c := fixture(4097)
	ctx := context.Background()
	for _, seed := range []ema.Seed{ema.SeedSMA, ema.SeedFirst} {
		o := options(14, 64, seed)
		r := mustCompute(t, h, l, c, o)
		e, err := ema.Compute(ctx, c, ema.Options{Period: o.MeanPeriod, Seed: seed})
		if err != nil {
			t.Fatal(err)
		}
		a, err := atr.Compute(ctx, h, l, c, atr.Options{Period: o.ATRPeriod})
		if err != nil {
			t.Fatal(err)
		}
		for i, m := range e.Values {
			if !e.Valid[i] || !a.Valid[i] {
				checkRow(t, r, i, false, 0, 0, 0)
				continue
			}
			checkRow(t, r, i, true, m, math.FMA(o.Multiplier, a.ATR[i], m), math.FMA(-o.Multiplier, a.ATR[i], m))
		}
	}
}
