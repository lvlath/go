// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test verifies the public convenience facades against Compute.
// Each facade must preserve the exact policy, readiness, ownership and errors.
package keltner_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/indicators/atr"
	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// TestKeltner_FacadeParity checks every new wrapper on unequal periods, empty
// histories and signed candles, with exact bitwise comparison against Compute.
//
// Implementation:
//   - Stage 1: Select an explicit policy and corresponding public facade.
//   - Stage 2: Compare detached full and short histories, then empty results.
//   - Stage 3: Mutate wrapper output and check the canonical artifact is unchanged.
//
// AI-Hints: a wrapper is not a second numerical kernel or a missing-data default.
func TestKeltner_FacadeParity(t *testing.T) {
	h, l, c := fixture(48)
	for i := range c { // Shift the same exact dyadic fixture through zero.
		h[i] -= 100
		l[i] -= 100
		c[i] -= 100
	}
	for _, tc := range facadeCases() {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			for _, n := range []int{0, 1, 6, 10, 19, 20, len(c)} {
				want := mustCompute(t, h[:n], l[:n], c[:n], tc.opts)
				got, err := tc.call(ctx, h[:n], l[:n], c[:n])
				if err != nil {
					t.Fatal(err)
				}
				checkEqual(t, got, want)
				// Empty output carries non-nil slices; nonempty output must not share storage.
				if n > 0 {
					last := n - 1
					got.Middle[last], got.Upper[last], got.Lower[last], got.Valid[last] = 7, 8, 6, !got.Valid[last]
					again := mustCompute(t, h[:n], l[:n], c[:n], tc.opts)
					checkEqual(t, again, want)
				}
			}
			got, err := tc.call(ctx, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			checkShape(t, got, 0)
		})
	}
}

// TestKeltner_FacadeErrorParity verifies that preset and seed facades preserve
// context, shape, price, geometry and dependency arithmetic failure identities.
// This includes failure precedence; the wrappers cannot sanitize invalid input.
func TestKeltner_FacadeErrorParity(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel() // Deterministic cancellation before the call; no sleeps.
	deadline, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	defer stop()
	for _, tc := range facadeCases() {
		t.Run(tc.name, func(t *testing.T) {
			for _, input := range []struct {
				name    string
				ctx     context.Context
				h, l, c []float64
				want    error
			}{
				{"nil-context", nil, nil, nil, []float64{1}, keltner.ErrNilContext},
				{"canceled", canceled, nil, nil, []float64{1}, context.Canceled},
				{"deadline", deadline, nil, nil, nil, context.DeadlineExceeded},
				{"nil-channel", ctx, nil, []float64{0}, []float64{0}, keltner.ErrNilInput},
				{"shape", ctx, []float64{}, []float64{0}, []float64{0}, keltner.ErrShape},
				{"nonfinite", ctx, []float64{1}, []float64{0}, []float64{math.NaN()}, keltner.ErrNonFinite},
				{"geometry", ctx, []float64{1}, []float64{0}, []float64{2}, keltner.ErrBar},
				{"TR-overflow", ctx, []float64{math.MaxFloat64}, []float64{-math.MaxFloat64}, []float64{0}, keltner.ErrOverflow},
			} {
				t.Run(input.name, func(t *testing.T) {
					r, err := tc.call(input.ctx, input.h, input.l, input.c)
					mustError(t, r, err, input.want)
					canonical, canonicalErr := keltner.Compute(input.ctx, input.h, input.l, input.c, tc.opts)
					mustError(t, canonical, canonicalErr, input.want)
					if errors.Is(input.want, keltner.ErrOverflow) && (!errors.Is(err, atr.ErrOverflow) || !errors.Is(canonicalErr, atr.ErrOverflow)) {
						t.Fatal("facade lost the underlying ATR overflow identity")
					}
				})
			}
		})
	}
}

// TestKeltner_SeedFacadeInvalidOptions verifies explicit option admission in
// both seed wrappers, including errors on empty histories and context priority.
func TestKeltner_SeedFacadeInvalidOptions(t *testing.T) {
	ctx := context.Background()
	for _, compute := range []func(context.Context, []float64, []float64, []float64, int, int, float64) (*keltner.Result, error){keltner.ComputeSMA, keltner.ComputeFirst} {
		for _, tc := range []keltner.Options{
			{}, {MeanPeriod: math.MaxInt, ATRPeriod: 1, Multiplier: 1},
			{MeanPeriod: 1, ATRPeriod: -1, Multiplier: 1},
			{MeanPeriod: 1, ATRPeriod: 1, Multiplier: math.Inf(-1)},
			{MeanPeriod: 1, ATRPeriod: 1, Multiplier: math.Copysign(0, -1)},
		} {
			r, err := compute(ctx, nil, nil, nil, tc.MeanPeriod, tc.ATRPeriod, tc.Multiplier)
			mustError(t, r, err, keltner.ErrInvalidOption)
			r, err = compute(nil, nil, nil, nil, tc.MeanPeriod, tc.ATRPeriod, tc.Multiplier)
			mustError(t, r, err, keltner.ErrNilContext)
		}
	}
}

// TestKeltner_SeedFacadeReadiness demonstrates that the only difference
// between the named seed wrappers is the centerline initialization policy.
func TestKeltner_SeedFacadeReadiness(t *testing.T) {
	h, l, c := fixture(16)
	for _, seed := range []ema.Seed{ema.SeedFirst, ema.SeedSMA} {
		want := mustCompute(t, h, l, c, options(12, 3, seed))
		compute := keltner.ComputeSMA
		ready := 11
		if seed == ema.SeedFirst {
			compute = keltner.ComputeFirst
			ready = 2
		}
		got, err := compute(context.Background(), h, l, c, 12, 3, 2)
		if err != nil {
			t.Fatal(err)
		}
		checkEqual(t, got, want)
		for i, valid := range got.Valid {
			if valid != (i >= ready) {
				t.Fatalf("seed=%v index=%d readiness=%v", seed, i, valid)
			}
		}
	}
}

// TestKeltner_FacadeBandOverflow checks that no seed or preset wrapper hides a
// final-band overflow after every dependency has produced finite output.
func TestKeltner_FacadeBandOverflow(t *testing.T) {
	const n = 25 // All supported policies have jointly ready rows before the last bar.
	c := make([]float64, n)
	for i := range c {
		c[i] = math.MaxFloat64
	}
	h, l := slices.Clone(c), slices.Clone(c)
	l[n-1] = 0 // A finite TR at the last bar creates positive ATR near a maximal center.
	for _, tc := range facadeCases() {
		t.Run(tc.name, func(t *testing.T) {
			r, err := tc.call(context.Background(), h, l, c)
			mustError(t, r, err, keltner.ErrOverflow)
			if errors.Is(err, atr.ErrOverflow) {
				t.Fatal("band overflow misclassified as dependency overflow")
			}
		})
	}
}
