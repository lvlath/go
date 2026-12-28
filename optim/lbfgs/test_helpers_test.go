// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test owns independent mathematical witnesses and typed assertions.
// The helpers never call private production kernels or share their storage.
package lbfgs_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

// profile supplies a reproducible, explicitly selected caller policy.
// It is not a library default and individual tests change only relevant fields.
func profile() lbfgs.Plan {
	return lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40,
		GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 64}
}

// mustErrorIs checks the sentinel identity, including joined errors.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want errors.Is(%v)", err, target)
	}
}

// isNilLike recognizes only supported typed-nil values without reflection.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if n, ok := value.(interface{ IsNil() bool }); ok {
		return n.IsNil()
	}
	return false
}

// mustNilState separates nil pointer presence from result validity.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool compares a behavioral invariant exactly.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt compares counts without numerical tolerances.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString compares deterministic protocol labels.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// near checks finite scalar agreement using a scale-aware absolute/relative bound.
// Zero tolerance demands exact numerical equality.
func near(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > tol*math.Max(1, math.Abs(want)) {
		t.Fatalf("got %.17g, want %.17g (scaled tolerance %.3g)", got, want, tol)
	}
}

// vector checks shape before comparing coordinates in their original order.
func vector(t *testing.T, got, want []float64, tol float64) {
	t.Helper()
	mustEqualInt(t, len(got), len(want), "vector dimension")
	for i, v := range got {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v-want[i]) > tol*math.Max(1, math.Abs(want[i])) {
			t.Fatalf("coordinate %d: got %.17g, want %.17g (tol=%g)", i, v, want[i], tol)
		}
	}
}

// failure asserts both the all-or-nothing publication law and every cause.
func failure(t *testing.T, r *lbfgs.Result, err error, targets ...error) {
	t.Helper()
	mustNilState(t, r, true, "failure result")
	for _, target := range targets {
		mustErrorIs(t, err, target)
	}
}

// point extracts both independent result vectors and fails at the test owner.
func point(t *testing.T, r *lbfgs.Result, err error) ([]float64, []float64) {
	t.Helper()
	if err != nil || r.IsNil() {
		t.Fatalf("unexpected solve failure: %v", err)
	}
	x, err := r.Point()
	if err != nil {
		t.Fatal(err)
	}
	g, err := r.Gradient()
	if err != nil {
		t.Fatal(err)
	}
	return x, g
}

// identity builds a unit-curvature quadratic with a known unique minimizer.
func identity(target []float64) lbfgs.Objective {
	return func(_ context.Context, x, g []float64) (float64, error) {
		var f float64
		for i, v := range x {
			g[i] = v - target[i]
			f += .5 * g[i] * g[i]
		}
		return f, nil
	}
}

// observation snapshots callback output before the borrowed slices expire.
// It is an external trace, not a reference to mutable solver state.
type observation struct {
	x, g []float64
	f    float64
}

// record wraps an objective for independent offline verification of trial order.
func record(fn lbfgs.Objective, log *[]observation) lbfgs.Objective {
	return func(ctx context.Context, x, g []float64) (float64, error) {
		f, err := fn(ctx, x, g)
		*log = append(*log, observation{append([]float64(nil), x...), append([]float64(nil), g...), f})
		return f, err
	}
}

// inner is an ordinary small-dimensional reference dot, independent of the
// compensated production reduction. It is used only with well-scaled fixtures.
func inner(a, b []float64) float64 {
	var v float64
	for i := range a {
		v += a[i] * b[i]
	}
	return v
}

// infinity computes the norm of an admitted finite reference vector.
func infinity(a []float64) float64 {
	var v float64
	for _, x := range a {
		v = math.Max(v, math.Abs(x))
	}
	return v
}

// diagonal produces a smooth SPD quadratic with geometrically modest scaling.
// The fixture's target and diagonal are allocated outside benchmark timers.
func diagonal(weights, target []float64) lbfgs.Objective {
	return func(_ context.Context, x, g []float64) (float64, error) {
		var f float64
		for i, v := range x {
			delta := v - target[i]
			g[i] = weights[i] * delta
			f += .5 * delta * g[i]
		}
		return f, nil
	}
}
