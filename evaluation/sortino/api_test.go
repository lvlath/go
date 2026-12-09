// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test verifies public policy shortcuts against the canonical facade.
// A wrapper must preserve all fields, both shape identities, cancellation and ownership.
package sortino_test

import (
	"context"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/sortino"
)

// TestSortino_FacadeParity checks both shortcuts across valid, undefined and failing calls.
// The canonical API, rather than a reimplemented shortcut, supplies expected policy behavior.
func TestSortino_FacadeParity(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	defer stop()
	largest, tiny := math.MaxFloat64, math.SmallestNonzeroFloat64
	for _, tc := range []struct {
		name      string
		ctx       context.Context
		r, target []float64
		k         float64
	}{
		{"mixed", ctx, []float64{-1, 2}, []float64{0, 0}, 8},
		{"empty nil", ctx, nil, nil, 12},
		{"empty allocated", ctx, []float64{}, nil, 0},
		{"no downside", ctx, []float64{1, 2}, []float64{1, 0}, largest},
		{"negative singleton", ctx, []float64{-largest}, []float64{largest}, 4},
		{"valid zero", ctx, []float64{-largest, largest}, []float64{largest, -largest}, largest},
		{"fractional K", ctx, []float64{-1, 2}, []float64{0, 0}, .25},
		{"negative zero K", ctx, []float64{-1, 2}, []float64{0, 0}, math.Copysign(0, -1)},
		{"annual revives rounded zero", ctx, []float64{-1, 1, tiny, 0}, []float64{0, 0, 0, 0}, 4},
		{"annual overflow only", ctx, []float64{-.5, .5, largest, 0}, []float64{0, 0, 0, 0}, 4},
		{"base overflow", ctx, []float64{-tiny, largest}, []float64{0, 0}, tiny},
		{"nil context", nil, []float64{math.NaN()}, nil, -1},
		{"already canceled", canceled, []float64{math.NaN()}, nil, -1},
		{"expired deadline", expired, nil, nil, math.Inf(1)},
		{"invalid K precedes shape", ctx, []float64{math.NaN()}, nil, -1},
		{"nan K precedes shape", ctx, nil, []float64{0}, math.NaN()},
		{"infinite K", ctx, nil, nil, math.Inf(-1)},
		{"missing target", ctx, []float64{math.NaN()}, nil, 0},
		{"missing returns", ctx, nil, []float64{math.NaN()}, 12},
		{"allocated shape", ctx, []float64{math.NaN()}, []float64{}, 0},
		{"nonfinite return", ctx, []float64{math.Inf(1)}, []float64{0}, 12},
		{"nonfinite target", ctx, []float64{1}, []float64{math.NaN()}, 12},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Preserve the input bits across each facade, including nonfinite values on failure.
			r0, t0 := slices.Clone(tc.r), slices.Clone(tc.target)
			canonical, canonicalErr := sortino.Compute(tc.ctx, tc.r, tc.target, sortino.Options{})
			got, err := sortino.ComputeDefault(tc.ctx, tc.r, tc.target)
			mustFacadeOutcome(t, got, err, canonical, canonicalErr)
			mustInputBits(t, tc.r, r0, "default returns")
			mustInputBits(t, tc.target, t0, "default target")
			canonical, canonicalErr = sortino.Compute(tc.ctx, tc.r, tc.target, sortino.Options{PeriodsPerYear: tc.k})
			got, err = sortino.ComputeWithAnnualization(tc.ctx, tc.r, tc.target, tc.k)
			mustFacadeOutcome(t, got, err, canonical, canonicalErr)
			mustInputBits(t, tc.r, r0, "annual returns")
			mustInputBits(t, tc.target, t0, "annual target")
		})
	}
}

// TestSortino_FacadeCancellation confirms that wrappers inherit the same logical polling boundaries.
// Each invocation receives a fresh context, so canonical parity cannot be manufactured by reusing cancellation.
func TestSortino_FacadeCancellation(t *testing.T) {
	r, target := fixture(2049)
	r0, t0 := slices.Clone(r), slices.Clone(target)
	for _, tc := range []struct {
		name string
		call func(context.Context, []float64, []float64) (*sortino.Result, error)
	}{
		{"default", sortino.ComputeDefault},
		{"annual", func(ctx context.Context, r, target []float64) (*sortino.Result, error) {
			return sortino.ComputeWithAnnualization(ctx, r, target, 12)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Admission, index zero, 1024, 2048 and final publication are separate boundaries.
			for _, at := range []int{1, 2, 3, 4, 5} {
				base, cancel := context.WithCancel(context.Background())
				ctx := &pollContext{Context: base, cancel: cancel, at: at}
				result, err := tc.call(ctx, r, target)
				cancel()
				mustErrorIs(t, err, context.Canceled)
				mustNilState(t, result, true, "wrapper cancellation")
				mustEqualInt(t, ctx.polls, at, "wrapper polls")
				mustInputBits(t, r, r0, "canceled returns")
				mustInputBits(t, target, t0, "canceled target")
			}
		})
	}
}

// TestSortino_FacadeOwnershipAliasedInputs verifies read-only behavior with overlapping slice storage.
// A result from one facade must remain independent of later calls and caller mutation.
func TestSortino_FacadeOwnershipAliasedInputs(t *testing.T) {
	backing := []float64{.01, .03, -.02, .04, .01, .02}
	r, target := backing[:5], backing[1:]
	before := slices.Clone(backing)
	want := *evaluate(t, r, target, 0)
	first, err := sortino.ComputeDefault(context.Background(), r, target)
	mustErrorIs(t, err, nil)
	second, err := sortino.ComputeWithAnnualization(context.Background(), r, target, 0)
	mustErrorIs(t, err, nil)
	mustResult(t, first, want)
	mustResult(t, second, want)
	mustInputBits(t, backing, before, "overlapping backing array")
	// Mutating either result or the original backing array cannot affect the other result.
	first.Value, first.Reason = 99, "caller-owned"
	clear(backing)
	mustResult(t, second, want)
}

// TestSortino_ValidationBeforeShortcuts protects both undefined classifications and exact equality.
// Nonfinite pairs must fail even when their raw values compare equal or earlier pairs have no downside.
func TestSortino_ValidationBeforeShortcuts(t *testing.T) {
	for _, bad := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		for _, tc := range []struct {
			r, target []float64
		}{
			{[]float64{bad}, []float64{bad}},
			{[]float64{1, 2, 3}, []float64{0, 1, bad}},
			{[]float64{-math.SmallestNonzeroFloat64, math.MaxFloat64, bad}, []float64{0, 0, 0}},
		} {
			r0, t0 := slices.Clone(tc.r), slices.Clone(tc.target)
			got, err := sortino.ComputeWithAnnualization(context.Background(), tc.r, tc.target, 12)
			mustErrorIs(t, err, sortino.ErrNonFinite)
			mustNilState(t, got, true, "finite admission before shortcut")
			mustInputBits(t, tc.r, r0, "invalid returns")
			mustInputBits(t, tc.target, t0, "invalid target")
		}
	}
	// An invalid pair at the next cancellation boundary has not yet been observed.
	// The first observed failure is cancellation, not the later finite-input error.
	r, target := fixture(1025)
	target[1024] = math.Inf(1)
	base, cancel := context.WithCancel(context.Background())
	defer cancel()
	ctx := &pollContext{Context: base, cancel: cancel, at: 3}
	got, err := sortino.ComputeDefault(ctx, r, target)
	mustErrorIs(t, err, context.Canceled)
	mustNilState(t, got, true, "poll before invalid pair")
	mustEqualInt(t, ctx.polls, 3, "cancellation precedence")
}
