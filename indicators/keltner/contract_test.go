// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test protects causal alignment, atomic failures and concurrent reads.
// The tests use only the public batch API and deterministic external fixtures.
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

// TestKeltner_PrefixCausality checks each finite historical prefix independently.
// Appending future bars may change neither readiness nor already published values.
// The two seed policies are tested across the warmup boundary and a gap.
func TestKeltner_PrefixCausality(t *testing.T) {
	h, l, c := fixture(41)
	for _, seed := range []ema.Seed{ema.SeedFirst, ema.SeedSMA} {
		o := options(7, 11, seed)
		full := mustCompute(t, h, l, c, o)
		for n := 0; n <= len(c); n++ {
			prefix := mustCompute(t, h[:n], l[:n], c[:n], o)
			for i := range prefix.Valid {
				checkRow(t, prefix, i, full.Valid[i], full.Middle[i], full.Upper[i], full.Lower[i])
			}
		}
	}
}

// TestKeltner_EmptyMatrix and its nonempty counterpart distinguish all nil/empty
// channel combinations and ensure a zero-valued result is not a missing pointer.
func TestKeltner_EmptyMatrix(t *testing.T) {
	choices := [][]float64{nil, {}, {0}}
	ctx := context.Background()
	o := options(1, 1, ema.SeedSMA)
	for _, h := range choices {
		for _, l := range choices {
			for _, c := range choices {
				r, err := keltner.Compute(ctx, h, l, c, o)
				switch {
				case len(h) == 0 && len(l) == 0 && len(c) == 0:
					if err != nil {
						t.Fatal(err)
					}
					checkShape(t, r, 0)
				case h == nil || l == nil || c == nil:
					mustError(t, r, err, keltner.ErrNilInput)
				case len(h) != len(l) || len(h) != len(c):
					mustError(t, r, err, keltner.ErrShape)
				default:
					if err != nil {
						t.Fatal(err)
					}
					checkShape(t, r, 1)
					checkRow(t, r, 0, true, 0, 0, 0)
				}
			}
		}
	}
}

// TestKeltner_LateFailuresAreAtomic protects validation beyond warmup, error
// precedence across indexes, dependency errors on a future bar and band overflow
// after a privately assembled valid row. Inputs remain unchanged on all failures.
func TestKeltner_LateFailuresAreAtomic(t *testing.T) {
	ctx := context.Background()
	o := options(1, 1, ema.SeedFirst)
	maxValue := math.MaxFloat64
	for _, tc := range []struct {
		name     string
		h, l, c  []float64
		want     error
		atrCause bool
	}{
		{"later-nonfinite-beats-earlier-geometry", []float64{0, 1, 2}, []float64{1, 0, 0}, []float64{0, 1, math.Inf(-1)}, keltner.ErrNonFinite, false},
		{"late-geometry", []float64{1, 2, 1}, []float64{0, 0, 0}, []float64{1, 1, 2}, keltner.ErrBar, false},
		{"late-band-overflow", []float64{0, maxValue}, []float64{0, 0}, []float64{0, maxValue}, keltner.ErrOverflow, false},
		{"late-gap-TR-overflow", []float64{maxValue, -maxValue}, []float64{maxValue, -maxValue}, []float64{maxValue, -maxValue}, keltner.ErrOverflow, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Preserve exact input bits even for non-finite failures.
			h0, l0, c0 := slices.Clone(tc.h), slices.Clone(tc.l), slices.Clone(tc.c)
			r, err := keltner.Compute(ctx, tc.h, tc.l, tc.c, o)
			mustError(t, r, err, tc.want)
			if errors.Is(err, atr.ErrOverflow) != tc.atrCause {
				t.Fatalf("ATR cause=%v, err=%v", tc.atrCause, err)
			}
			for i := range tc.c {
				equalFloat(t, i, "input high", tc.h[i], h0[i])
				equalFloat(t, i, "input low", tc.l[i], l0[i])
				equalFloat(t, i, "input close", tc.c[i], c0[i])
			}
		})
	}
}

// TestKeltner_MaskedWidthDoesNotOverflow proves that no undefined band is
// evaluated, even when the multiplier would overflow a ready band.
// The required dependency TR remains finite and is still computed.
func TestKeltner_MaskedWidthDoesNotOverflow(t *testing.T) {
	o := keltner.Options{MeanPeriod: 2, ATRPeriod: 1, Multiplier: math.MaxFloat64, Seed: ema.SeedSMA}
	r := mustCompute(t, []float64{2}, []float64{0}, []float64{1}, o)
	checkRow(t, r, 0, false, 0, 0, 0)
}

// TestKeltner_CancellationEmptyPublication ensures even empty history observes
// context at entry and immediately before returning its detached empty artifact.
func TestKeltner_CancellationEmptyPublication(t *testing.T) {
	o := options(1, 1, ema.SeedSMA)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	probe := &countingContext{Context: ctx, cancel: cancel}
	r, err := keltner.Compute(probe, nil, nil, nil, o)
	if err != nil {
		t.Fatal(err)
	}
	checkShape(t, r, 0)
	for i := 1; i <= probe.calls; i++ {
		base, stop := context.WithCancel(context.Background())
		counted := &countingContext{Context: base, cancel: stop, limit: i}
		r, err := keltner.Compute(counted, nil, nil, nil, o)
		stop()
		mustError(t, r, err, context.Canceled)
	}
}

// TestKeltner_ConcurrentImmutableHistory exercises independent computations
// over shared read-only input. Parallel subtests own their testing.T and results.
// Race detection verifies that the compositor retains no shared mutable workspace.
func TestKeltner_ConcurrentImmutableHistory(t *testing.T) {
	h, l, c := fixture(2051)
	for _, tc := range facadeCases() {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			want := mustCompute(t, h, l, c, tc.opts)
			got, err := tc.call(context.Background(), h, l, c)
			if err != nil {
				t.Fatal(err)
			}
			checkEqual(t, got, want)
			got.Middle[0] = 999 // Mutate only this subtest's own artifact.
			checkRow(t, want, 0, false, 0, 0, 0)
		})
	}
}
