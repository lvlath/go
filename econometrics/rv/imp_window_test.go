// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv_test exercises public window, error and resource contracts.
// This file checks temporal precedence, ownership and cancellation externally.
package rv_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/econometrics/rv"
)

// TestWindows checks contiguous counts, exact rolling outputs, prefix invariance and detached access.
func TestWindows(t *testing.T) {
	for _, w := range []int{2, 3, 5, math.MaxInt} {
		r := grid(1, -2, 0, 3, 1, 1, 1, 0, 0, 2, 3, 4, 5, 6, 7)
		r[4].Valid = false
		r[4].LogReturn = math.NaN()
		r[5].Valid = false
		r[8].Reset = true
		r[9].Reset = true
		v := run(t, r, w)
		oracle(t, r, w, v.Points)
		if w <= len(r) {
			for k := w - 1; k < len(r); k++ {
				part := run(t, r[k-w+1:], w)
				if part.Points[w-1] != v.Points[k] {
					t.Fatal("chunk", k)
				}
			}
		}
		for k := 1; k <= len(r); k++ {
			q := run(t, r[:k], w)
			if q.Points[k-1] != v.Points[k-1] {
				t.Fatal("prefix")
			}
		}
		for i := range r {
			r[i].LogReturn = -r[i].LogReturn
		}
		q := run(t, r, w)
		for i := range q.Points {
			if q.Points[i] != v.Points[i] {
				t.Fatal("sign")
			}
		}
		p, e := v.At(0)
		if e != nil || p != v.Points[0] {
			t.Fatal(p, e)
		}
		v.Points[0].EndNS = 99
		if r[0].EndNS != 1 {
			t.Fatal("alias")
		}
	}
}

// TestAdmission locks the structural error order and nil-safe result access.
func TestAdmission(t *testing.T) {
	ctx := context.Background()
	o := rv.Options{CadenceNS: 1, Window: 2}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	late := grid(math.MaxFloat64, 0, 0, 0, math.NaN())
	late[4].EndNS = 7
	bad := grid(math.NaN())
	early := grid(0)
	early[0].EndNS = 0
	dupe := grid(0, 0)
	dupe[1].EndNS = 1
	for _, tc := range []struct {
		ctx context.Context
		r   []rv.Observation
		o   rv.Options
		err error
	}{{nil, nil, rv.Options{}, rv.ErrNilContext}, {cancelled, nil, rv.Options{}, context.Canceled}, {ctx, nil, rv.Options{}, rv.ErrOptions}, {ctx, nil, o, rv.ErrNilInput}, {ctx, []rv.Observation{}, o, rv.ErrEmptyInput}, {ctx, make([]rv.Observation, rv.MaxRows+1), o, rv.ErrLimit}, {ctx, late, o, rv.ErrGrid}, {ctx, bad, o, rv.ErrNonFinite}, {ctx, early, o, rv.ErrGrid}, {ctx, dupe, o, rv.ErrGrid}, {ctx, grid(math.MaxFloat64, 0), o, rv.ErrOverflow}} {
		v, e := rv.Compute(tc.ctx, tc.r, tc.o)
		if v != nil || !errors.Is(e, tc.err) {
			t.Fatalf("got %v %v want %v", v, e, tc.err)
		}
	}
	_, e := rv.Compute(ctx, late, o)
	mustErrorIs(t, e, rv.ErrGrid)
	mustEqualString(t, e.Error(), "rv: row 4 field EndNS: rv: inconsistent grid", "late grid witness")
	var v *rv.VariationResult
	if !v.IsNil() {
		t.Fatal("nil")
	}
	if _, e = v.At(0); !errors.Is(e, rv.ErrNilResult) {
		t.Fatal(e)
	}
	v = &rv.VariationResult{}
	if v.IsNil() {
		t.Fatal("non-nil")
	}
	for _, i := range []int{-1, 0} {
		if _, e = v.At(i); !errors.Is(e, rv.ErrIndex) {
			t.Fatal(e)
		}
	}
}

// TestCancellation interrupts normal ready-row publication at successive logical polls.
func TestCancellation(t *testing.T) {
	r := grid(1, 2, 3)
	for stop := 1; stop <= 20; stop++ {
		base, cancel := context.WithCancel(context.Background())
		c := &countedContext{Context: base, stop: stop, cancel: cancel}
		v, e := rv.Compute(c, r, rv.Options{CadenceNS: 1, Window: 2})
		if c.calls >= stop {
			if v != nil || !errors.Is(e, context.Canceled) {
				t.Fatalf("poll %d: %v %v", stop, v, e)
			}
		} else if e != nil || v == nil {
			t.Fatal(e)
		}
		cancel()
	}
}

// TestConcurrent checks independent calls sharing read-only observations under race instrumentation.
func TestConcurrent(t *testing.T) {
	r := grid(1, 2, 3, 4)
	want := run(t, r, 2).Points
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			v, e := rv.Compute(context.Background(), r, rv.Options{CadenceNS: 1, Window: 2})
			if e == nil {
				for j, p := range v.Points {
					if p != want[j] {
						e = fmt.Errorf("row %d", j)
						break
					}
				}
			}
			errs <- e
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		if e != nil {
			t.Fatal(e)
		}
	}
}

// TestGridBoundaries proves that time is relative to the first endpoint and
// remains compulsory across gap/reset rows, including at MaxInt64.
func TestGridBoundaries(t *testing.T) {
	ctx := context.Background()
	o := rv.Options{CadenceNS: 5, Window: 2}
	rows := []rv.Observation{{EndNS: math.MaxInt64 - 10, Valid: true}, {EndNS: math.MaxInt64 - 5, Valid: false, LogReturn: math.Inf(1), Reset: true}, {EndNS: math.MaxInt64, Valid: true}}
	v, e := rv.Compute(ctx, rows, o)
	if e != nil {
		t.Fatal(e)
	}
	if v.Points[1].Status != rv.Gap || v.Points[2].Count != 1 {
		t.Fatal(v)
	}
	rows[1].EndNS++
	if v, e = rv.Compute(ctx, rows, o); v != nil || !errors.Is(e, rv.ErrGrid) {
		t.Fatal(v, e)
	}
	rows = grid(1, 2)
	rows[0].EndNS = 7
	rows[1].EndNS = 12
	if _, e = rv.Compute(ctx, rows, o); e != nil {
		t.Fatal(e)
	}
}

// TestBlockCancellation reaches later validation and calculation blocks without timers.
func TestBlockCancellation(t *testing.T) {
	r := grid(make([]float64, 385)...)
	o := rv.Options{CadenceNS: 1, Window: math.MaxInt}
	// Entry, four validation blocks, phase boundary, four window blocks, publication.
	for stop := 1; stop <= 11; stop++ {
		base, cancel := context.WithCancel(context.Background())
		c := &countedContext{Context: base, stop: stop, cancel: cancel}
		v, e := rv.Compute(c, r, o)
		cancel()
		if v != nil || !errors.Is(e, context.Canceled) || c.calls != stop {
			t.Fatalf("poll %d got %v %v calls=%d", stop, v, e, c.calls)
		}
	}
}

// TestWarmupOverflowReset permits wide transient state before a gap or reset.
func TestWarmupOverflowReset(t *testing.T) {
	r := grid(math.MaxFloat64, math.MaxFloat64, 0, 1, 2, 3)
	r[2].Valid = false
	r[2].LogReturn = math.Inf(-1)
	r[3].Reset = true
	v := run(t, r, 3)
	oracle(t, r, 3, v.Points)
}

// TestProjectionsPreserveAdmission checks that convenience queries cannot hide
// later grid errors, overflow, cancellation or the final scheduled gap.
func TestProjectionsPreserveAdmission(t *testing.T) {
	ctx := context.Background()
	opts := rv.Options{CadenceNS: 1, Window: 3}
	rows := grid(1, -2, 0, 3, 1, 0)
	rows[5].Valid = false
	rows[5].LogReturn = math.Inf(-1)
	result := run(t, rows, opts.Window)
	for i, want := range result.Points {
		point, err := rv.ComputeAt(ctx, rows, opts, i)
		if err != nil || point != want {
			t.Fatalf("index %d: got %+v, %v want %+v", i, point, err, want)
		}
	}
	point, err := rv.ComputeLast(ctx, rows, opts)
	if err != nil || point != result.Points[len(rows)-1] || point.Status != rv.Gap {
		t.Fatalf("last scheduled gap lost: %+v %v", point, err)
	}
	for _, i := range []int{-1, len(rows), math.MaxInt} {
		point, err = rv.ComputeAt(ctx, rows, opts, i)
		mustErrorIs(t, err, rv.ErrIndex)
		if point != (rv.Point{}) {
			t.Fatal("lookup failure published data")
		}
	}
	bad := grid(math.MaxFloat64, 0, 0, math.NaN())
	bad[3].EndNS++
	point, err = rv.ComputeAt(ctx, bad, opts, -1)
	mustErrorIs(t, err, rv.ErrGrid)
	if point != (rv.Point{}) {
		t.Fatal(point)
	}
	bad[3].EndNS--
	bad[3].Valid = false
	point, err = rv.ComputeAt(ctx, bad, opts, 0)
	mustErrorIs(t, err, rv.ErrOverflow)
	if point != (rv.Point{}) {
		t.Fatal(point)
	}
	for _, tc := range []struct {
		rows []rv.Observation
		want error
	}{{nil, rv.ErrNilInput}, {[]rv.Observation{}, rv.ErrEmptyInput}} {
		point, err = rv.ComputeLast(ctx, tc.rows, opts)
		mustErrorIs(t, err, tc.want)
		if point != (rv.Point{}) {
			t.Fatal(point)
		}
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	point, err = rv.ComputeLast(cancelled, rows, opts)
	mustErrorIs(t, err, context.Canceled)
	if point != (rv.Point{}) {
		t.Fatal(point)
	}
}

// TestAcceptanceVectors records literal expected states independently of the
// rational oracle, especially the removed pair and gap-induced history reset.
func TestAcceptanceVectors(t *testing.T) {
	const c = 0x1.921fb54442d18p+0
	rows := grid(1, -2, 0, 3)
	result := run(t, rows, 3)
	want := []rv.Point{
		{EndNS: 1, Count: 1, Status: rv.Warmup},
		{EndNS: 2, Count: 2, Status: rv.Warmup},
		{EndNS: 3, Count: 3, Status: rv.Ready, Variance: 5, Volatility: math.Sqrt(5), Bipower: 2 * c, PositiveExcess: 5 - 2*c},
		{EndNS: 4, Count: 3, Status: rv.Ready, Variance: 13, Volatility: math.Sqrt(13), PositiveExcess: 13},
	}
	for i, p := range result.Points {
		if p != want[i] {
			t.Fatalf("row %d got %+v want %+v", i, p, want[i])
		}
	}
	rows = grid(0, 0, 0, 2, 3)
	rows[2].Valid = false
	rows[2].Reset = true
	rows[2].LogReturn = math.NaN()
	result = run(t, rows, 2)
	oracle(t, rows, 2, result.Points)
	if result.Points[1] != (rv.Point{EndNS: 2, Count: 2, Status: rv.Ready}) || result.Points[2] != (rv.Point{EndNS: 3, Status: rv.Gap}) || result.Points[3] != (rv.Point{EndNS: 4, Count: 1, Status: rv.Warmup}) || result.Points[4].Variance != 13 || result.Points[4].Bipower != 6*c {
		t.Fatalf("gap or zero semantics lost: %+v", result.Points)
	}
}

// TestChunkOverlap compares all retained suffix rows after each possible split,
// not only the first complete window. The overlap preserves original masks.
func TestChunkOverlap(t *testing.T) {
	rows := grid(1, 2, 0, 3, -4, 5, 6, 7, 8, 0, 2, -1, 3, 4, 5, 6, 7, 8, 9, 10)
	rows[5].Valid = false
	rows[6].Valid = false
	rows[10].Reset = true
	rows[11].Reset = true
	for _, w := range []int{2, 3, 6, 19, math.MaxInt} {
		full := run(t, rows, w)
		for split := 1; split < len(rows); split++ {
			// Avoid calculating split-(W-1) until the overlap is bounded by split.
			start := split - min(split, w-1)
			part := run(t, rows[start:], w)
			for i := split; i < len(rows); i++ {
				if part.Points[i-start] != full.Points[i] {
					t.Fatalf("w=%d split=%d index=%d", w, split, i)
				}
			}
		}
	}
}

// TestResultOwnership proves detached points and structural typed-nil semantics.
func TestResultOwnership(t *testing.T) {
	var absent *rv.VariationResult
	var nilable interface{ IsNil() bool } = absent
	mustNilState(t, nilable, true, "typed nil")
	rows := grid(1, 2, 3, 4)
	result := run(t, rows, 2)
	mustNilState(t, result, false, "successful result")
	point, err := result.At(1)
	if err != nil {
		t.Fatal(err)
	}
	original := point
	point.Variance = 999
	if result.Points[1] != original {
		t.Fatal("At aliases Points")
	}
	result.Points[1].Variance = 777
	if rows[1].LogReturn != 2 {
		t.Fatal("result aliases input")
	}
	rows[1].LogReturn = 99
	if result.Points[1].Variance != 777 {
		t.Fatal("input aliases result")
	}
	point, err = result.At(len(result.Points))
	mustErrorIs(t, err, rv.ErrIndex)
	if point != (rv.Point{}) {
		t.Fatal(point)
	}
}

// TestResourceBoundary admits exactly MaxRows without a Window-sized buffer.
// A short history must allocate no more for MaxInt than for any W>n.
func TestResourceBoundary(t *testing.T) {
	rows := make([]rv.Observation, rv.MaxRows)
	for i := range rows {
		rows[i] = rv.Observation{EndNS: int64(i + 1), Valid: true, LogReturn: math.MaxFloat64}
	}
	result := run(t, rows, math.MaxInt)
	mustEqualInt(t, len(result.Points), rv.MaxRows, "maximum admitted rows")
	last, err := result.At(rv.MaxRows - 1)
	if err != nil || last != (rv.Point{EndNS: rv.MaxRows, Count: rv.MaxRows, Status: rv.Warmup}) {
		t.Fatal(last, err)
	}
	short := grid(math.MaxFloat64, math.MaxFloat64)
	ctx := context.Background()
	measure := func(w int) float64 {
		return testing.AllocsPerRun(5, func() {
			if result, err := rv.Compute(ctx, short, rv.Options{CadenceNS: 1, Window: w}); err != nil || result.IsNil() {
				t.Fatal(result, err)
			}
		})
	}
	if small, huge := measure(len(short)+1), measure(math.MaxInt); huge > small {
		t.Fatalf("allocations depend on W: short=%g huge=%g", small, huge)
	}
}

// TestAdditionalAdmission checks a deadline cause, both infinity signs,
// invalid cadences and input-order precedence across different failing rows.
func TestAdditionalAdmission(t *testing.T) {
	ctx := context.Background()
	opts := rv.Options{CadenceNS: 1, Window: 2}
	deadline, cancel := context.WithDeadline(ctx, time.Unix(0, 0))
	defer cancel()
	result, err := rv.Compute(deadline, nil, rv.Options{})
	mustErrorIs(t, err, context.DeadlineExceeded)
	mustNilState(t, result, true, "deadline")
	for _, bad := range []rv.Options{{CadenceNS: 0, Window: 2}, {CadenceNS: -1, Window: 2}, {CadenceNS: 1, Window: 1}, {CadenceNS: 1, Window: math.MinInt}} {
		result, err = rv.Compute(ctx, nil, bad)
		mustErrorIs(t, err, rv.ErrOptions)
		mustNilState(t, result, true, "options")
	}
	for _, x := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		rows := grid(0, x, 0)
		rows[2].EndNS++
		result, err = rv.Compute(ctx, rows, opts)
		mustErrorIs(t, err, rv.ErrNonFinite)
		mustEqualString(t, err.Error(), "rv: row 1 field LogReturn: rv: nonfinite observed return", "earlier payload witness")
		mustNilState(t, result, true, "earlier payload")
		rows[1].EndNS = -1
		result, err = rv.Compute(ctx, rows, opts)
		mustErrorIs(t, err, rv.ErrGrid)
		mustNilState(t, result, true, "same-row grid")
	}
}

// TestLastScheduledAccess protects nilability, caller ownership and readiness.
// Last must never scan backward for a ready coordinate or recompute the input.
func TestLastScheduledAccess(t *testing.T) {
	var absent *rv.VariationResult
	point, err := absent.Last()
	mustErrorIs(t, err, rv.ErrNilResult)
	if point != (rv.Point{}) {
		t.Fatal(point)
	}
	for _, result := range []*rv.VariationResult{{}, {Points: []rv.Point{}}} {
		point, err = result.Last()
		mustErrorIs(t, err, rv.ErrIndex)
		if point != (rv.Point{}) {
			t.Fatal(point)
		}
	}
	rows := grid(1, 2, 3, 4, 0, 0)
	rows[4].Valid = false
	rows[4].LogReturn = math.NaN()
	for _, tc := range []struct {
		length int
		status rv.Status
	}{{4, rv.Ready}, {5, rv.Gap}, {6, rv.Warmup}} {
		result := run(t, rows[:tc.length], 2)
		point, err = result.Last()
		if err != nil || point != result.Points[tc.length-1] || point.Status != tc.status {
			t.Fatalf("length=%d point=%+v error=%v", tc.length, point, err)
		}
		projected, err := rv.ComputeLast(context.Background(), rows[:tc.length], rv.Options{CadenceNS: 1, Window: 2})
		if err != nil || projected != point {
			t.Fatalf("projection mismatch: %+v %v", projected, err)
		}
		// A detached scalar copy may be changed without editing the result.
		point.EndNS = -1
		if result.Points[tc.length-1].EndNS == -1 {
			t.Fatal("Last aliases result")
		}
		// The current caller-owned slice, not an old saved length, is authoritative.
		result.Points = result.Points[:1]
		point, err = result.Last()
		if err != nil || point != result.Points[0] {
			t.Fatal(point, err)
		}
		result.Points = nil
		point, err = result.Last()
		mustErrorIs(t, err, rv.ErrIndex)
		if point != (rv.Point{}) {
			t.Fatal(point)
		}
	}
}
