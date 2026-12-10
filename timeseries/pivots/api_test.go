// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots_test verifies facade projections, cancellation and result ownership.
// AI-Hint: a directional facade must validate even observations that produce no selected event.

package pivots_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/timeseries/pivots"
)

// TestDetectSymmetric_ExplicitPolicy proves equivalence to explicit asymmetric API calls
// with equal shoulders, including errors, masks, and construction without eager buffers.
func TestDetectSymmetric_ExplicitPolicy(t *testing.T) {
	ctx := context.Background()
	x := []float64{1, 3, 5, 3, 2, math.NaN(), 0, -1, 2, 0, -2, 1, 0}
	mask := []bool{true, true, true, true, true, false, true, true, true, true, true, true, true}
	for _, shoulder := range []int{1, 2, 3, len(x), math.MaxInt / 2} {
		opts := pivots.Options{Left: shoulder, Right: shoulder}
		result, err := pivots.DetectSymmetric(ctx, x, mask, shoulder)
		if err != nil || result.IsNil() || result.Events == nil {
			t.Fatalf("shoulder=%d result=%v error=%v", shoulder, result, err)
		}
		mustEvents(t, result.Events, oracle(x, mask, opts))
		s, err := pivots.NewSymmetric(shoulder)
		if err != nil {
			t.Fatal(err)
		}
		// Validate both published events and the exact original-grid suffix at each step.
		for j, value := range x {
			mustEvents(t, push(t, s, value, mask[j]), timeOracle(x, mask, opts, j))
		}
		checkTail(t, s.Snapshot(), x, mask, opts)
	}
	for _, shoulder := range []int{math.MinInt, -1, 0, math.MaxInt/2 + 1, math.MaxInt} {
		result, err := pivots.DetectSymmetric(ctx, x, nil, shoulder)
		mustErrorIs(t, err, pivots.ErrOption)
		mustNilState(t, result, true, "invalid symmetric result")
		s, err := pivots.NewSymmetric(shoulder)
		mustErrorIs(t, err, pivots.ErrOption)
		if s != nil {
			t.Fatal("invalid symmetric constructor published a stream")
		}
	}
	// The facade must still give context precedence over invalid shoulder and shape.
	result, err := pivots.DetectSymmetric(nil, x, []bool{}, 0)
	mustErrorIs(t, err, pivots.ErrNilContext)
	mustNilState(t, result, true, "nil-context symmetric result")
	result, err = pivots.DetectSymmetric(ctx, x, []bool{}, 1)
	mustErrorIs(t, err, pivots.ErrShape)
	mustNilState(t, result, true, "shape failure symmetric result")
}

// TestDirectionalProjection_Subsets checks mixed, all-selected, none-selected and
// empty outcomes against independent mathematics, with no hidden mask compression.
func TestDirectionalProjection_Subsets(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name string
		x    []float64
		mask []bool
		opts pivots.Options
	}{
		{name: "mixed", x: []float64{1, 4, 2, -2, 3, 3, 0, 4, 1}, opts: unit},
		{name: "peaks_only", x: []float64{0, 4, 2}, opts: unit},
		{name: "troughs_only", x: []float64{0, -4, -2}, opts: unit},
		{name: "plateau", x: []float64{0, 3, 3, 2}, opts: unit},
		{name: "empty", opts: unit},
		{name: "oversized", x: []float64{1, 3, 2}, opts: pivots.Options{Left: math.MaxInt - 2, Right: 1}},
		{name: "masked_asymmetric", x: []float64{1, 2, 4, 2, math.Inf(1), 2, 1, 0, 3, 2, 1},
			mask: []bool{true, true, true, true, false, true, true, true, true, true, true}, opts: pivots.Options{Left: 2, Right: 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := oracle(tc.x, tc.mask, tc.opts)
			for _, facade := range directionalFacades() {
				got, err := facade.detect(ctx, tc.x, tc.mask, tc.opts)
				if err != nil || got == nil {
					t.Fatalf("kind=%d result=%v error=%v", facade.kind, got, err)
				}
				expected := selectOracleKind(want, facade.kind)
				mustEvents(t, got, expected)
				// A proper subset must not pin the discarded canonical array.
				if len(expected) != len(want) && cap(got) != len(expected) {
					t.Fatalf("projection retains capacity=%d, length=%d", cap(got), len(got))
				}
			}
		})
	}
}

// TestDirectionalProjection_ErrorPrecedence anchors all batch admission failures
// for both projections, including already-expired contexts and masked nonfinite payloads.
func TestDirectionalProjection_ErrorPrecedence(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, release := context.WithDeadline(ctx, time.Unix(0, 0))
	defer release()
	for _, facade := range directionalFacades() {
		for _, tc := range []struct {
			ctx  context.Context
			x    []float64
			mask []bool
			opts pivots.Options
			want error
		}{
			{nil, []float64{math.NaN()}, []bool{}, pivots.Options{}, pivots.ErrNilContext},
			{canceled, []float64{math.NaN()}, []bool{}, pivots.Options{}, context.Canceled},
			{expired, nil, nil, unit, context.DeadlineExceeded},
			{ctx, []float64{math.NaN()}, []bool{}, pivots.Options{}, pivots.ErrOption},
			{ctx, []float64{math.NaN()}, []bool{}, unit, pivots.ErrShape},
			{ctx, []float64{math.NaN()}, nil, unit, pivots.ErrNonFinite},
			{ctx, []float64{math.Inf(-1)}, nil, pivots.Options{Left: 100, Right: 100}, pivots.ErrNonFinite},
			{ctx, []float64{1, 4, 2, math.Inf(1)}, nil, unit, pivots.ErrNonFinite},
		} {
			got, err := facade.detect(tc.ctx, tc.x, tc.mask, tc.opts)
			mustErrorIs(t, err, tc.want)
			if got != nil {
				t.Fatalf("kind=%d published partial projection: %v", facade.kind, got)
			}
		}
	}
}

// TestDirectionalProjection_Cancellation cancels at each extra context poll after
// the canonical batch would have succeeded: compaction, subset copying and publication.
func TestDirectionalProjection_Cancellation(t *testing.T) {
	const n = 2048 // Alternation creates >256 selected events and several copy blocks.
	x := make([]float64, n)
	for i := range x {
		x[i] = float64(i % 2)
	}
	canonical, stop := countingContext(t, math.MaxInt)
	defer stop()
	if _, err := pivots.Detect(canonical, x, nil, unit); err != nil {
		t.Fatal(err)
	}
	for _, facade := range directionalFacades() {
		probe, release := countingContext(t, math.MaxInt)
		got, err := facade.detect(probe, x, nil, unit)
		release()
		if err != nil {
			t.Fatal(err)
		}
		mustEvents(t, got, selectOracleKind(oracle(x, nil, unit), facade.kind))
		if probe.calls <= canonical.calls+2 {
			t.Fatal("projection did not poll across its multi-block work")
		}
		for boundary := canonical.calls + 1; boundary <= probe.calls; boundary++ {
			ctx, cancel := countingContext(t, boundary)
			partial, err := facade.detect(ctx, x, nil, unit)
			cancel()
			mustErrorIs(t, err, context.Canceled)
			if partial != nil {
				t.Fatalf("projection published on cancellation poll %d", boundary)
			}
		}
	}
}

// TestResult_DetachedOwnership verifies that input edits, result edits and repeated
// calls cannot modify another artifact. Presence is independent of ledger contents.
func TestResult_DetachedOwnership(t *testing.T) {
	ctx := context.Background()
	x := []float64{1, 5, 0, 4, -1, 2}
	mask := []bool{true, true, true, true, true, true}
	want := oracle(x, mask, unit)
	first, err := pivots.DetectResult(ctx, x, mask, unit)
	if err != nil {
		t.Fatal(err)
	}
	second, err := pivots.DetectResult(ctx, x, mask, unit)
	if err != nil {
		t.Fatal(err)
	}
	peaks, err := pivots.DetectPeaks(ctx, x, mask, unit)
	if err != nil {
		t.Fatal(err)
	}
	// Modify independent caller-owned buffers only after each successful operation.
	x[1], mask[2] = 999, false
	first.Events[0].Value = -999
	mustEvents(t, second.Events, want)
	mustEvents(t, peaks, selectOracleKind(want, pivots.Peak))
	peaks[0].Value = 555
	mustEvents(t, second.Events, want)
	mustNilState(t, &pivots.Result{}, false, "zero result pointer")
	mustNilState(t, second, false, "successful result")
	mustNilState(t, (*pivots.Result)(nil), true, "typed nil result")
}
