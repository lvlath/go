// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test checks admission, cancellation and read-only ownership.
// This file exercises every logical poll on a multi-pass input.
package tailrisk_test

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// TestAdmission checks conflicting invalid inputs, canonical empty success and pointer nilability.
func TestAdmission(t *testing.T) {
	l := tailrisk.Level{Numerator: 1, Denominator: 2}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, c := range []struct {
		ctx  context.Context
		l    tailrisk.Level
		want error
	}{{nil, tailrisk.Level{}, tailrisk.ErrNilContext}, {ctx, tailrisk.Level{}, context.Canceled}, {context.Background(), tailrisk.Level{}, tailrisk.ErrLevel}, {context.Background(), tailrisk.Level{Denominator: 1}, tailrisk.ErrLevel}, {context.Background(), tailrisk.Level{Numerator: 1, Denominator: 1}, tailrisk.ErrLevel}, {context.Background(), tailrisk.Level{Numerator: 5, Denominator: 4}, tailrisk.ErrLevel}} {
		r, e := tailrisk.Compute(c.ctx, nil, c.l)
		if r != (tailrisk.Result{}) || !errors.Is(e, c.want) {
			t.Fatalf("admission: %+v %v", r, e)
		}
	}
	r := compute(t, nil, tailrisk.Level{Numerator: 2, Denominator: 4})
	if r != (tailrisk.Result{Level: l}) {
		t.Fatalf("empty: %+v", r)
	}
	var p *tailrisk.Result
	if !p.IsNil() || r.IsNil() {
		t.Fatal("nilability")
	}
}

// TestCancellationEveryCheckpoint cancels every logical checkpoint in a 777-row multi-pass computation.
func TestCancellationEveryCheckpoint(t *testing.T) {
	x := make([]int64, 777)
	for i := range x {
		x[i] = int64(777 - i)
	}
	before := slices.Clone(x)
	l := tailrisk.Level{Numerator: 5, Denominator: 8}
	probe := newPollContext(1 << 30)
	defer probe.cancel()
	if _, e := tailrisk.Compute(probe, x, l); e != nil {
		t.Fatal(e)
	}
	const expectedPolls = 1 + 4 + 10*4 + 4 + 1 + 1
	if probe.calls != expectedPolls {
		t.Fatalf("poll count %d, want %d", probe.calls, expectedPolls)
	}
	for stop := 1; stop <= probe.calls; stop++ {
		ctx := newPollContext(stop)
		r, e := tailrisk.Compute(ctx, x, l)
		ctx.cancel()
		if r != (tailrisk.Result{}) || !errors.Is(e, context.Canceled) || !slices.Equal(x, before) {
			t.Fatalf("checkpoint %d: %+v %v", stop, r, e)
		}
	}
	ctx := newPollContext(2)
	r, e := tailrisk.Compute(ctx, nil, l)
	ctx.cancel()
	if r != (tailrisk.Result{}) || !errors.Is(e, context.Canceled) {
		t.Fatal("empty publication")
	}
}

// TestSyntheticAdmission checks the exact native payload limit without constructing an impossible slice.
func TestSyntheticAdmission(t *testing.T) {
	maxN := int(^uint(0)>>1) / 16
	l := tailrisk.Level{Numerator: 1, Denominator: 2}
	if got, e := tailrisk.AdmitForTest(context.Background(), l, maxN); e != nil || got != l {
		t.Fatal(got, e)
	}
	if got, e := tailrisk.AdmitForTest(context.Background(), l, maxN+1); !errors.Is(e, tailrisk.ErrSize) || got != (tailrisk.Level{}) {
		t.Fatal(got, e)
	}
	if _, e := tailrisk.AdmitForTest(context.Background(), tailrisk.Level{}, maxN+1); !errors.Is(e, tailrisk.ErrLevel) {
		t.Fatal(e)
	}
}

// TestConcurrentReadOnlyCalls protects detached results and read-only shared input.
func TestConcurrentReadOnlyCalls(t *testing.T) {
	x := []int64{9, 1, 5, 0, 0, -5, 7, 7, 13, 3, 2, 9}
	l := tailrisk.Level{Numerator: 5, Denominator: 8}
	want := compute(t, x, l)
	type answer struct {
		r   tailrisk.Result
		err error
	}
	ch := make(chan answer, 16)
	for i := 0; i < cap(ch); i++ {
		go func() { r, e := tailrisk.Compute(context.Background(), x, l); ch <- answer{r, e} }()
	}
	for i := 0; i < cap(ch); i++ {
		a := <-ch
		if a.err != nil || a.r != want {
			t.Fatalf("concurrent report %+v %v", a.r, a.err)
		}
	}
}

// TestDeadline verifies the context's original cancellation category.
func TestDeadline(t *testing.T) {
	ctx, cancel := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer cancel()
	r, e := tailrisk.Compute(ctx, []int64{1}, tailrisk.Level{Numerator: 1, Denominator: 2})
	if r != (tailrisk.Result{}) || !errors.Is(e, context.DeadlineExceeded) {
		t.Fatal(r, e)
	}
}

// TestCancellationAtChunkBoundaries verifies every poll on adjacent input sizes,
// including a final short copy and an exhausted-run merge tail.
func TestCancellationAtChunkBoundaries(t *testing.T) {
	const stride = 256
	level := tailrisk.Level{Numerator: 5, Denominator: 8}
	for _, n := range []int{1, 2, 255, 256, 257, 511, 512, 513} {
		x := make([]int64, n)
		for i := range x {
			x[i] = int64((n - i) % 17)
		}
		before := slices.Clone(x)
		probe := newPollContext(1 << 30)
		_, err := tailrisk.Compute(probe, x, level)
		probe.cancel()
		if err != nil {
			t.Fatal(err)
		}
		chunks := (n + stride - 1) / stride
		passes := 0
		for width := 1; width < n; width *= 2 {
			passes++
		} // Fixture sizes are bounded.
		want := 1 + chunks + passes*chunks + chunks + 1 + 1
		if probe.calls != want {
			t.Fatalf("n=%d polls=%d want=%d", n, probe.calls, want)
		}
		for stop := 1; stop <= want; stop++ {
			ctx := newPollContext(stop)
			got, e := tailrisk.Compute(ctx, x, level)
			ctx.cancel()
			if got != (tailrisk.Result{}) || !errors.Is(e, context.Canceled) || !slices.Equal(x, before) {
				t.Fatalf("n=%d poll=%d got=%+v err=%v", n, stop, got, e)
			}
		}
	}
}

// TestDetachedReports mutates the input only after return and verifies that
// published witnesses remain unchanged and independent calls do not reuse state.
func TestDetachedReports(t *testing.T) {
	x := []int64{1, 2, 3, 10}
	l := tailrisk.Level{Numerator: 5, Denominator: 8}
	r := compute(t, x, l)
	want := r
	x[3] = 1000
	next := compute(t, x, l)
	if r != want || next == r {
		t.Fatal("result ownership or stale computation")
	}
	checkReference(t, next, integrated(x, l))
}
