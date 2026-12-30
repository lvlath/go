// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal_test verifies directed endpoint arithmetic and result ownership.
// Rational comparisons detect both inward rounding and unnecessary outward ULP steps.
package conformal_test

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"slices"
	"sync"
	"testing"

	"github.com/lvlath/go/ml/conformal"
)

// TestNoNarrowing checks wide bounds, signed zero, touching and negative targets.
func TestNoNarrowing(t *testing.T) {
	wide := conformal.Bounds{Lower: -3, Upper: 2}
	rows := []conformal.Example{{Base: wide, Target: 0}, {Base: wide, Target: -3}, {Base: wide, Target: 2}, {Base: point(math.Copysign(0, -1)), Target: 0}}
	p := plan(1, 5, 4)
	r := mustFit(t, rows, p)
	mustOracle(t, rows, p, r)
	mustFloat(t, r.Radius, 0, "clamped score")
	mustEqualInt(t, r.Equal, 4, "zero ties")
	out := mustApply(t, r.Model, []conformal.Bounds{wide, point(math.Copysign(0, -1)), {Lower: -math.MaxFloat64, Upper: math.MaxFloat64}})
	mustBounds(t, out.Intervals[0], wide)
	mustBounds(t, out.Intervals[1], point(0))
	mustBounds(t, out.Intervals[2], conformal.Bounds{Lower: -math.MaxFloat64, Upper: math.MaxFloat64})
}

// TestIntervalsTouch anchors closed endpoint membership and a real finite zero forecast.
func TestIntervalsTouch(t *testing.T) {
	r := mustFit(t, points(0, -2, 0, 1, -1), plan(2, 5, 4))
	b, ok := mustApply(t, r.Model, []conformal.Bounds{point(3)}).At(0)
	if !ok {
		t.Fatal("missing interval")
	}
	mustBounds(t, b, conformal.Bounds{Lower: 2, Upper: 4})
	for _, y := range []float64{2, 3, 4} {
		if !(b.Lower <= y && y <= b.Upper) {
			t.Fatalf("closed endpoint excluded: %g", y)
		}
	}
	for _, y := range []float64{math.Nextafter(2, math.Inf(-1)), math.Nextafter(4, math.Inf(1))} {
		if b.Lower <= y && y <= b.Upper {
			t.Fatalf("extra outward step: %g", y)
		}
	}
	zero := mustFit(t, points(0, 0), plan(1, 2, 1))
	b, ok = mustApply(t, zero.Model, []conformal.Bounds{point(0)}).At(0)
	if !ok {
		t.Fatal("finite zero is absent")
	}
	mustBounds(t, b, point(0))
}

// TestLargeCancellation verifies that an irrelevant opposite-side subtraction cannot overflow.
// It also tests the explicit failure policy for a non-finite TwoSum intermediate.
func TestLargeCancellation(t *testing.T) {
	maxFinite := math.MaxFloat64
	for _, row := range []conformal.Example{
		{Base: conformal.Bounds{Lower: -maxFinite, Upper: maxFinite}, Target: maxFinite},
		{Base: conformal.Bounds{Lower: -maxFinite, Upper: maxFinite}, Target: -maxFinite},
		{Base: conformal.Bounds{Lower: -maxFinite, Upper: maxFinite / 2}, Target: maxFinite},
		{Base: conformal.Bounds{Lower: -maxFinite / 2, Upper: maxFinite}, Target: -maxFinite},
		{Base: point(maxFinite), Target: math.Nextafter(maxFinite, 0)},
		{Base: point(-maxFinite), Target: math.Nextafter(-maxFinite, 0)},
	} {
		p := plan(1, 2, 1)
		r := mustFit(t, []conformal.Example{row}, p)
		mustOracle(t, []conformal.Example{row}, p, r)
		mustMinimalOuter(t, r.Radius, exactScore(row), true)
	}
	// Here the rounded sum is finite but z=s-a rounds to +Inf: b is MaxFloat64,
	// a=-1.5 ULP at that scale. The contract rejects the intermediate overflow.
	a := -3 * math.Ldexp(1, 970)
	if math.IsInf(a+maxFinite, 0) || !math.IsInf((a+maxFinite)-a, 1) {
		t.Fatal("intermediate-overflow fixture is not active")
	}
	row := conformal.Example{Base: point(a), Target: -maxFinite}
	if exactScore(row).Cmp(rat(maxFinite)) >= 0 {
		t.Fatal("fixture's exact distance must be finite")
	}
	mustFitError(context.Background(), t, []conformal.Example{row}, plan(1, 2, 1), conformal.ErrNumeric, 0)
}

// TestOutwardRounding uses exact rational witnesses at both endpoints and score formation.
// The midpoint ties and subnormal cases catch round-to-nearest and unconditional Nextafter bugs.
func TestOutwardRounding(t *testing.T) {
	delta := math.Ldexp(1, -54)
	for _, row := range []conformal.Example{
		{Base: point(1), Target: -delta}, {Base: point(-1), Target: delta},
		{Base: point(0), Target: math.SmallestNonzeroFloat64},
		{Base: point(0), Target: -math.SmallestNonzeroFloat64},
		{Base: point(1), Target: -math.Ldexp(3, -54)},
		{Base: point(2), Target: 1},
		{Base: point(1), Target: math.Nextafter(1, 0)},
	} {
		r := mustFit(t, []conformal.Example{row}, plan(1, 2, 1))
		mustMinimalOuter(t, r.Radius, exactScore(row), true)
	}
	for _, radius := range []float64{0, delta, math.Ldexp(3, -54), math.SmallestNonzeroFloat64, 1, 2, math.Ldexp(1, 900)} {
		r := mustFit(t, points(0, radius), plan(1, 2, 8))
		preds := []conformal.Bounds{point(1), point(-1), point(0), point(math.Copysign(0, -1)), point(radius), point(-radius), {Lower: -2, Upper: 3}}
		out := mustApply(t, r.Model, preds)
		for i, p := range preds {
			lo := new(big.Rat).Sub(rat(p.Lower), rat(radius))
			hi := new(big.Rat).Add(rat(p.Upper), rat(radius))
			mustMinimalOuter(t, out.Intervals[i].Lower, lo, false)
			mustMinimalOuter(t, out.Intervals[i].Upper, hi, true)
		}
		if radius == delta {
			mustFloat(t, out.Intervals[0].Upper, math.Nextafter(1, math.Inf(1)), "1+2^-54")
			mustFloat(t, out.Intervals[1].Lower, math.Nextafter(-1, math.Inf(-1)), "-1-2^-54")
		}
		if radius == 1 {
			mustBounds(t, out.Intervals[0], conformal.Bounds{Lower: 0, Upper: 2})
		}
	}
}

// TestRationalEndpointGrid exercises both signs, cancellation and large exponent differences.
// All generated operands are well inside the finite binary64 range, so errors are unexpected.
func TestRationalEndpointGrid(t *testing.T) {
	rng := rand.New(rand.NewSource(87123))
	for trial := 0; trial < 64; trial++ {
		radius := math.Ldexp(float64(rng.Intn(31)+1), rng.Intn(1900)-950)
		r := mustFit(t, points(0, radius), plan(1, 2, 24))
		preds := make([]conformal.Bounds, 24)
		for i := range preds {
			x := math.Ldexp(float64(rng.Intn(65)-32), rng.Intn(1900)-950)
			y := math.Ldexp(float64(rng.Intn(65)-32), rng.Intn(1900)-950)
			preds[i] = conformal.Bounds{Lower: min(x, y), Upper: max(x, y)}
		}
		out := mustApply(t, r.Model, preds)
		for i, p := range preds {
			b, ok := out.At(i)
			if !ok {
				t.Fatal("missing finite row")
			}
			mustMinimalOuter(t, b.Lower, new(big.Rat).Sub(rat(p.Lower), rat(radius)), false)
			mustMinimalOuter(t, b.Upper, new(big.Rat).Add(rat(p.Upper), rat(radius)), true)
			if b.Lower > p.Lower || b.Upper < p.Upper {
				t.Fatal("base narrowed")
			}
		}
	}
}

// TestNumericOverflow distinguishes ordinary and outward-only overflow, including late rows.
func TestNumericOverflow(t *testing.T) {
	ctx := context.Background()
	maxFinite := math.MaxFloat64
	delta := math.SmallestNonzeroFloat64
	for _, row := range []conformal.Example{{Base: point(maxFinite), Target: -delta}, {Base: point(-maxFinite), Target: delta}, {Base: point(-maxFinite), Target: maxFinite}} {
		mustFitError(ctx, t, []conformal.Example{{}, row}, plan(1, 2, 2), conformal.ErrNumeric, 1)
	}
	for _, radius := range []float64{delta, maxFinite} {
		model := mustFit(t, points(0, radius), plan(1, 2, 3)).Model
		for _, b := range []conformal.Bounds{point(-maxFinite), point(maxFinite)} {
			mustApplyError(ctx, t, model, []conformal.Bounds{point(0), b}, conformal.ErrNumeric, 1)
		}
		// Full input validation precedes even an obvious arithmetic overflow.
		mustApplyError(ctx, t, model, []conformal.Bounds{point(maxFinite), {Lower: 1, Upper: 0}}, conformal.ErrBounds, 1)
	}
	// Exact MaxFloat64 endpoints are legal; unconditional Nextafter would reject them.
	r := mustFit(t, points(0, maxFinite), plan(1, 2, 1))
	mustBounds(t, mustApply(t, r.Model, []conformal.Bounds{point(0)}).Intervals[0], conformal.Bounds{Lower: -maxFinite, Upper: maxFinite})
}

// TestInvalidModel and TestApplyAdmission protect precedence and unavailable-model validation.
func TestInvalidModel(t *testing.T) {
	ctx := context.Background()
	var zero conformal.Calibration
	bad := []conformal.Bounds{{Lower: 1, Upper: 0}}
	mustApplyError(nil, t, zero, bad, conformal.ErrNilContext, -1)
	c, cancel := context.WithCancel(ctx)
	cancel()
	mustApplyError(c, t, zero, bad, context.Canceled, -1)
	mustApplyError(ctx, t, zero, bad, conformal.ErrModel, -1)
	mustApplyError(ctx, t, zero, nil, conformal.ErrModel, -1)
}

// TestApplyAdmission verifies all validation classes for both model availability states.
func TestApplyAdmission(t *testing.T) {
	ctx := context.Background()
	for _, p := range []conformal.Plan{plan(1, 2, 2), plan(1, 10, 2)} {
		r := mustFit(t, points(0, 1), p)
		bad := conformal.Bounds{Lower: 1, Upper: 0}
		mustApplyError(ctx, t, r.Model, []conformal.Bounds{bad, bad, bad}, conformal.ErrBudget, -1)
		mustApplyError(ctx, t, r.Model, []conformal.Bounds{point(0), bad}, conformal.ErrBounds, 1)
		for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			mustApplyError(ctx, t, r.Model, []conformal.Bounds{{Lower: v, Upper: 0}}, conformal.ErrBounds, 0)
			mustApplyError(ctx, t, r.Model, []conformal.Bounds{{Lower: 0, Upper: v}}, conformal.ErrBounds, 0)
		}
		out := mustApply(t, r.Model, nil)
		mustEqualBool(t, out.Finite, r.Finite, "empty availability")
		mustEqualInt(t, out.Count, 0, "empty count")
		mustEqualBool(t, out.Intervals != nil, r.Finite, "empty slice identity")
		out = mustApply(t, r.Model, []conformal.Bounds{point(0), point(2)})
		mustEqualInt(t, out.Count, 2, "nonempty count")
		if !r.Finite && out.Intervals != nil {
			t.Fatal("unavailable output allocated")
		}
	}
}

// TestNilabilityAndAt tests the structural Nilable interface and mutable result safety.
func TestNilabilityAndAt(t *testing.T) {
	var f *conformal.FitResult
	var r *conformal.IntervalResult
	mustNilState(t, f, true, "typed nil fit")
	mustNilState(t, r, true, "typed nil intervals")
	mustNilState(t, nil, true, "nil interface")
	mustNilState(t, conformal.Calibration{}, false, "value model")
	mustNilState(t, &conformal.FitResult{}, false, "allocated fit")
	mustNilState(t, &conformal.IntervalResult{}, false, "allocated intervals")
	for _, v := range []*conformal.IntervalResult{r, {}, {Finite: true, Count: 1}, {Finite: true, Count: 0, Intervals: []conformal.Bounds{point(0)}}} {
		b, ok := v.At(0)
		if ok || b != (conformal.Bounds{}) {
			t.Fatal("invalid result exposed a row")
		}
	}
	r = &conformal.IntervalResult{Finite: true, Count: 1, Intervals: []conformal.Bounds{point(0)}}
	for _, i := range []int{-1, 1, math.MaxInt} {
		b, ok := r.At(i)
		if ok || b != (conformal.Bounds{}) {
			t.Fatalf("invalid index %d", i)
		}
	}
	b, ok := r.At(0)
	if !ok {
		t.Fatal("valid point is absent")
	}
	b.Lower = 100
	mustBounds(t, r.Intervals[0], point(0))
	if b.Lower != 100 {
		t.Fatal("value copy not changed")
	}
}

// TestMutateResult checks calibration input and output isolation without reflection.
func TestMutateResult(t *testing.T) {
	rows := points(0, -2, 0, 1, -1)
	p := plan(2, 5, 4)
	r := mustFit(t, rows, p)
	model := r.Model
	preds := []conformal.Bounds{point(3), {Lower: -3, Upper: 2}}
	before := slices.Clone(preds)
	want := mustApply(t, model, preds)
	// Diagnostic edits and input replacement cannot affect the copied private state.
	r.Radius, r.Count, r.Rank, r.Below, r.Equal, r.Finite = 99, -1, 0, 0, 0, false
	rows[0] = conformal.Example{Base: point(99), Target: 0}
	p.Alpha = conformal.Fraction{}
	got := mustApply(t, r.Model, preds)
	if !slices.Equal(got.Intervals, want.Intervals) || !slices.Equal(before, preds) {
		t.Fatal("diagnostics or Fit input affected Apply")
	}
	got.Intervals[0] = point(777)
	preds[1] = point(888)
	if !slices.Equal(mustApply(t, model, before).Intervals, want.Intervals) {
		t.Fatal("Apply retained mutable buffers")
	}
	r.Model = conformal.Calibration{}
	mustBounds(t, mustApply(t, model, before).Intervals[0], conformal.Bounds{Lower: 2, Upper: 4})
}

// TestApplyWrappers confirms both single-row projections preserve the canonical facade's semantics.
func TestApplyWrappers(t *testing.T) {
	ctx := context.Background()
	for _, p := range []conformal.Plan{plan(1, 2, 2), plan(1, 10, 2)} {
		m := mustFit(t, points(0, 0), p).Model
		for _, x := range []float64{0, -2, math.MaxFloat64} {
			want, wok := mustApply(t, m, []conformal.Bounds{point(x)}).At(0)
			b, ok, err := conformal.ApplyPoint(ctx, m, x)
			if err != nil {
				t.Fatal(err)
			}
			mustEqualBool(t, ok, wok, "point wrapper availability")
			mustBounds(t, b, want)
		}
		base := conformal.Bounds{Lower: -2, Upper: 3}
		want, wok := mustApply(t, m, []conformal.Bounds{base}).At(0)
		b, ok, err := conformal.ApplyOne(ctx, m, base)
		if err != nil {
			t.Fatal(err)
		}
		mustBounds(t, b, want)
		mustEqualBool(t, ok, wok, "one wrapper availability")
		b, ok, err = conformal.ApplyPoint(ctx, m, math.NaN())
		mustErrorIs(t, err, conformal.ErrBounds)
		if ok || b != (conformal.Bounds{}) {
			t.Fatal("wrapper returned partial result")
		}
	}
	b, ok, err := conformal.ApplyOne(nil, conformal.Calibration{}, point(0))
	mustErrorIs(t, err, conformal.ErrNilContext)
	if ok || b != (conformal.Bounds{}) {
		t.Fatal("wrapper returned partial result")
	}
}

// TestApplyCancellation exhausts each checkpoint with and without a finite interval payload.
func TestApplyCancellation(t *testing.T) {
	rows := make([]conformal.Bounds, 513)
	for _, p := range []conformal.Plan{plan(1, 2, 513), plan(1, 10, 513)} {
		model := mustFit(t, points(0, 0), p).Model
		probe := newStepContext(0)
		r, err := conformal.Apply(probe, model, rows)
		probe.cancel()
		if err != nil {
			t.Fatal(err)
		}
		want := 10
		if !r.Finite {
			want = 7
		}
		mustEqualInt(t, probe.calls, want, "Apply checkpoint schedule")
		for stop := 1; stop <= probe.calls; stop++ {
			c := newStepContext(stop)
			mustApplyError(c, t, model, rows, context.Canceled, -1)
			c.cancel()
		}
	}
}

// TestConcurrentApply shares only immutable models and stable inputs between workers.
// Workers own their returned buffers and report errors to the test goroutine.
func TestConcurrentApply(t *testing.T) {
	m := mustFit(t, points(0, -2, 0, 1, -1), plan(2, 5, 8)).Model
	preds := []conformal.Bounds{point(3), point(-3), {Lower: -2, Upper: 5}}
	want := mustApply(t, m, preds).Intervals
	const workers = 12
	failures := make(chan error, workers)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 64; i++ {
				r, err := conformal.Apply(context.Background(), m, preds)
				if err != nil || r == nil || !slices.Equal(r.Intervals, want) {
					failures <- fmt.Errorf("concurrent apply: %w", err)
					return
				}
				r.Intervals[0] = point(float64(i))
			}
		}()
	}
	wg.Wait()
	close(failures)
	for err := range failures {
		t.Error(err)
	}
}

// FuzzOutwardBounds checks arbitrary binary64 endpoint encodings without constructing private state.
// Exact rational witnesses are required for successful finite results; invalid inputs and
// explicit arithmetic-range failures must never publish partial intervals.
func FuzzOutwardBounds(f *testing.F) {
	for _, seed := range [][3]uint64{{0, 0, 0}, {math.Float64bits(1), math.Float64bits(1), math.Float64bits(math.Ldexp(1, -54))}, {1, 1, 1}, {math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), 1}, {0x7ff8000000000001, 0, 0}} {
		f.Add(seed[0], seed[1], seed[2])
	}
	f.Fuzz(func(t *testing.T, lbits, ubits, rbits uint64) {
		l, u, radius := math.Float64frombits(lbits), math.Float64frombits(ubits), math.Abs(math.Float64frombits(rbits))
		if math.IsInf(radius, 0) || math.IsNaN(radius) {
			t.Skip()
		}
		model := mustFit(t, points(0, radius), plan(1, 2, 1)).Model
		out, err := conformal.Apply(context.Background(), model, []conformal.Bounds{{Lower: l, Upper: u}})
		if math.IsNaN(l) || math.IsNaN(u) || math.IsInf(l, 0) || math.IsInf(u, 0) || l > u {
			mustErrorIs(t, err, conformal.ErrBounds)
			mustNilState(t, out, true, "invalid bounds")
			return
		}
		admitted := admitsOuter(l, -radius, false) && admitsOuter(u, radius, true)
		if !admitted {
			mustErrorIs(t, err, conformal.ErrNumeric)
			mustNilState(t, out, true, "arithmetic failure")
			return
		}
		if err != nil {
			t.Fatalf("spurious arithmetic failure on admitted operands: %v", err)
		}
		if out == nil || !out.Finite || len(out.Intervals) != 1 {
			t.Fatal("missing result")
		}
		mustMinimalOuter(t, out.Intervals[0].Lower, new(big.Rat).Sub(rat(l), rat(radius)), false)
		mustMinimalOuter(t, out.Intervals[0].Upper, new(big.Rat).Add(rat(u), rat(radius)), true)
	})
}

// TestApplyWrapperOverflowAndCancellation checks error identity and atomicity for
// one-row convenience calls, including finite models whose outward endpoints overflow.
func TestApplyWrapperOverflowAndCancellation(t *testing.T) {
	ctx := context.Background()
	m := mustFit(t, points(0, math.MaxFloat64), plan(1, 2, 1)).Model
	for _, x := range []float64{-math.MaxFloat64, math.MaxFloat64} {
		b, ok, err := conformal.ApplyPoint(ctx, m, x)
		mustErrorIs(t, err, conformal.ErrNumeric)
		if ok || b != (conformal.Bounds{}) {
			t.Fatal("overflowed wrapper published an interval")
		}
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	b, ok, err := conformal.ApplyPoint(c, conformal.Calibration{}, math.NaN())
	mustErrorIs(t, err, context.Canceled)
	if ok || b != (conformal.Bounds{}) {
		t.Fatal("canceled wrapper published an interval")
	}
}
