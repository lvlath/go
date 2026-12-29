// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test verifies facade equivalence and lossless status propagation.
// The projections must not define a separate estimator or conceal empty cohorts.
package tailrisk_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// TestPresetEquivalence checks the entire Result, including exact mass strings,
// across realistic signed input, extrema, equivalent levels and empty cohorts.
func TestPresetEquivalence(t *testing.T) {
	ctx := context.Background()
	for _, preset := range []struct {
		name  string
		call  func(context.Context, []int64) (tailrisk.Result, error)
		level tailrisk.Level
	}{
		{"95", tailrisk.Compute95, tailrisk.Level{Numerator: 95, Denominator: 100}},
		{"99", tailrisk.Compute99, tailrisk.Level{Numerator: 99, Denominator: 100}},
	} {
		t.Run(preset.name, func(t *testing.T) {
			for _, x := range [][]int64{nil, {}, {0, 0, 0}, {-9, -7, -2}, {math.MinInt64, 1 << 53, 1<<53 + 1, math.MaxInt64}, {0, 5, 1, 0, 9, 9, 100, 25, 0, 1, -4, -2}} {
				want := compute(t, x, preset.level)
				before := slices.Clone(x)
				got, err := preset.call(ctx, x)
				if err != nil || got != want || math.Float64bits(got.ES) != math.Float64bits(want.ES) || !slices.Equal(x, before) {
					t.Fatalf("preset got=%+v err=%v want=%+v", got, err, want)
				}
			}
		})
	}
}

// TestProjectionEquivalence anchors exact VaR, rounded ES bits and definition
// for both success states. A scalar zero alone is never used to infer readiness.
func TestProjectionEquivalence(t *testing.T) {
	ctx := context.Background()
	for _, level := range []tailrisk.Level{{Numerator: 5, Denominator: 8}, {Numerator: 19, Denominator: 20}, {Numerator: 1, Denominator: math.MaxUint32}} {
		for _, x := range [][]int64{nil, {}, {0}, {-7, -2, -9}, {math.MaxInt64}, {1<<53 + 1}, {math.MinInt64}, {0, 0, 10, 10}, {1, 2, 3, 10}} {
			want := compute(t, x, level)
			before := slices.Clone(x)
			v, vd, err := tailrisk.ComputeVaR(ctx, x, level)
			if err != nil || v != want.VaR || vd != want.Defined {
				t.Fatalf("VaR projection: %d %t %v; want %+v", v, vd, err, want)
			}
			es, ed, err := tailrisk.ComputeRoundedES(ctx, x, level)
			if err != nil || math.Float64bits(es) != math.Float64bits(want.ES) || ed != want.Defined || !slices.Equal(x, before) {
				t.Fatalf("ES projection: %g %t %v; want %+v", es, ed, err, want)
			}
		}
	}
}

// TestFacadeErrors verifies that all wrappers preserve the canonical error
// category and clear their public values, including late cancellation.
func TestFacadeErrors(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, stop := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer stop()
	valid := tailrisk.Level{Numerator: 5, Denominator: 8}
	x := []int64{3, 1, 10, 2}
	for _, tc := range []struct {
		ctx   context.Context
		level tailrisk.Level
		want  error
	}{
		{nil, tailrisk.Level{}, tailrisk.ErrNilContext},
		{cancelled, tailrisk.Level{}, context.Canceled},
		{deadline, valid, context.DeadlineExceeded},
		{context.Background(), tailrisk.Level{}, tailrisk.ErrLevel},
	} {
		v, vd, e := tailrisk.ComputeVaR(tc.ctx, x, tc.level)
		if v != 0 || vd || !errors.Is(e, tc.want) {
			t.Fatalf("VaR failure: %d %t %v", v, vd, e)
		}
		es, ed, e := tailrisk.ComputeRoundedES(tc.ctx, x, tc.level)
		if math.Float64bits(es) != 0 || ed || !errors.Is(e, tc.want) {
			t.Fatalf("ES failure: %g %t %v", es, ed, e)
		}
		// Presets cannot fail for a user-supplied invalid level, only context or size.
		if tc.ctx != nil && tc.ctx.Err() == nil {
			continue
		}
		for _, call := range []func(context.Context, []int64) (tailrisk.Result, error){tailrisk.Compute95, tailrisk.Compute99} {
			r, e := call(tc.ctx, x)
			if r != (tailrisk.Result{}) || !errors.Is(e, tc.want) {
				t.Fatalf("preset failure: %+v %v", r, e)
			}
		}
	}
	// On four rows, final publication is the seventh context check: admission,
	// copy, two merge passes, exact scan, pre-format gate, final gate.
	const finalPoll = 7
	for _, call := range []func(context.Context, []int64) (tailrisk.Result, error){tailrisk.Compute95, tailrisk.Compute99} {
		ctx := newPollContext(finalPoll)
		r, e := call(ctx, x)
		ctx.cancel()
		if r != (tailrisk.Result{}) || !errors.Is(e, context.Canceled) {
			t.Fatalf("late preset: %+v %v", r, e)
		}
	}
	ctx := newPollContext(finalPoll)
	v, d, e := tailrisk.ComputeVaR(ctx, x, valid)
	ctx.cancel()
	if v != 0 || d || !errors.Is(e, context.Canceled) {
		t.Fatalf("late VaR: %d %t %v", v, d, e)
	}
	ctx = newPollContext(finalPoll)
	es, d, e := tailrisk.ComputeRoundedES(ctx, x, valid)
	ctx.cancel()
	if math.Float64bits(es) != 0 || d || !errors.Is(e, context.Canceled) {
		t.Fatalf("late ES: %g %t %v", es, d, e)
	}
}

// TestStructuralNilability checks pointer presence through the same method set
// as core.Nilable without forcing a graph import into the scalar package.
func TestStructuralNilability(t *testing.T) {
	var pointer *tailrisk.Result
	var nilable interface{ IsNil() bool } = pointer
	if !nilable.IsNil() {
		t.Fatal("typed nil must remain detectable")
	}
	zero := tailrisk.Result{}
	empty := compute(t, nil, tailrisk.Level{Numerator: 1, Denominator: 2})
	defined := compute(t, []int64{0}, tailrisk.Level{Numerator: 1, Denominator: 2})
	for _, r := range []*tailrisk.Result{&zero, &empty, &defined} {
		nilable = r
		if nilable.IsNil() {
			t.Fatal("non-nil report classified as absent")
		}
	}
}
