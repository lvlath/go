// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public chronological detector contract.
// Fixtures and checks are self-contained; no internal test exports or reflection are used.

package cusum_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/timeseries/cusum"
)

// TestCUSUM_GoldenStandard pins both crossing scores and the absolute indices in the exact dyadic reference sequence.
func TestCUSUM_GoldenStandard(t *testing.T) {
	assertEvents(t, mustDetect(t, goldenSeries(), nil, goldenOptions()), []cusum.Event{{Index: 2, Side: cusum.Up, Score: 3.5}, {Index: 4, Side: cusum.Down, Score: 3}})
}

// TestCUSUM_GapEliminatesEvent requires a masked slot to remove the later crossing without shifting earlier event indices.
func TestCUSUM_GapEliminatesEvent(t *testing.T) {
	assertEvents(t, mustDetect(t, goldenSeries(), []bool{true, true, true, false, true}, goldenOptions()), []cusum.Event{{Index: 2, Side: cusum.Up, Score: 3.5}})
}

// TestCUSUM_ZeroAllowanceRepeatedEvents checks inclusive threshold comparisons and dual reset across repeated crossings.
func TestCUSUM_ZeroAllowanceRepeatedEvents(t *testing.T) {
	assertEvents(t, mustDetect(t, []float64{1, 1, 1, 1}, nil, cusum.Options{Scale: 1, Threshold: 2}), []cusum.Event{{Index: 1, Side: cusum.Up, Score: 2}, {Index: 3, Side: cusum.Up, Score: 2}})
}

// TestCUSUM_ExtremeOppositeScaleNoOverflow requires a finite quotient for opposite signed maximum magnitudes, in both directions.
func TestCUSUM_ExtremeOppositeScaleNoOverflow(t *testing.T) {
	m := math.MaxFloat64
	for _, sign := range []float64{1, -1} {
		side := cusum.Up
		if sign < 0 {
			side = cusum.Down
		}
		assertEvents(t, mustDetect(t, []float64{sign * m}, nil, cusum.Options{Center: -sign * m, Scale: m, Threshold: 2}), []cusum.Event{{Index: 0, Side: side, Score: 2}})
	}
}

// TestCUSUM_Validation checks option domains, admission precedence, empty results, and masked versus admitted non-finite payloads.
func TestCUSUM_Validation(t *testing.T) {
	o := goldenOptions()
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	bad := []cusum.Options{{}, {Scale: -1, Threshold: 1}, {Scale: math.Inf(1), Threshold: 1}, {Scale: math.NaN(), Threshold: 1}, {Center: math.NaN(), Scale: 1, Threshold: 1}, {Center: math.Inf(-1), Scale: 1, Threshold: 1}, {Scale: 1, Allowance: -1, Threshold: 1}, {Scale: 1, Allowance: math.NaN(), Threshold: 1}, {Scale: 1, Allowance: math.Inf(1), Threshold: 1}, {Scale: 1, Threshold: -1}, {Scale: 1, Threshold: math.NaN()}, {Scale: 1, Threshold: math.Inf(1)}}
	for _, v := range bad {
		s, err := cusum.New(v)
		mustErrorIs(t, err, cusum.ErrOption)
		if s != nil {
			t.Fatal("invalid New published stream")
		}
		out, err := cusum.Detect(ctx, []float64{math.NaN()}, []bool{}, v)
		mustErrorIs(t, err, cusum.ErrOption)
		if out != nil {
			t.Fatal(out)
		}
	}
	cases := []struct {
		ctx  context.Context
		x    []float64
		mask []bool
		o    cusum.Options
		err  error
	}{
		{nil, nil, []bool{true}, cusum.Options{}, cusum.ErrInput},
		{canceled, nil, []bool{true}, cusum.Options{}, context.Canceled},
		{ctx, []float64{math.NaN()}, []bool{}, o, cusum.ErrShape},
		{ctx, nil, []bool{false}, o, cusum.ErrShape},
		{ctx, []float64{2, 2, math.NaN()}, nil, o, cusum.ErrValue},
		{ctx, []float64{math.Inf(1)}, nil, o, cusum.ErrValue},
		{ctx, []float64{math.Inf(-1)}, nil, o, cusum.ErrValue},
		{ctx, []float64{math.MaxFloat64, math.NaN()}, nil, cusum.Options{Scale: math.SmallestNonzeroFloat64, Threshold: 1}, cusum.ErrRange},
	}
	for i, c := range cases {
		out, err := cusum.Detect(c.ctx, c.x, c.mask, c.o)
		if out != nil {
			t.Fatalf("case %d partial output: %v", i, out)
		}
		mustErrorIs(t, err, c.err)
	}
	for _, mask := range [][]bool{nil, {}} {
		assertEvents(t, mustDetect(t, nil, mask, o), nil)
	}
	assertEvents(t, mustDetect(t, []float64{math.NaN(), math.Inf(1)}, []bool{false, false}, o), nil)
	assertEvents(t, mustDetect(t, make([]float64, 1000), nil, o), nil)
}

// TestCUSUM_CancellationAtomic cancels at deterministic polling boundaries and requires no partially published events.
func TestCUSUM_CancellationAtomic(t *testing.T) {
	for _, c := range []struct{ n, at int }{{0, 2}, {3, 2}, {1024, 2}, {513, 4}} {
		base, cancel := context.WithCancel(context.Background())
		ctx := &pollContext{Context: base, cancel: cancel, at: c.at}
		x := make([]float64, c.n)
		for i := range x {
			x[i] = 3
		}
		got, err := cusum.Detect(ctx, x, nil, goldenOptions())
		cancel()
		mustErrorIs(t, err, context.Canceled)
		if got != nil {
			t.Fatal("published partial events", got)
		}
	}
}

// TestCUSUM_PrefixAndOwnership checks future-suffix independence, read-only inputs, and detached result ownership.
func TestCUSUM_PrefixAndOwnership(t *testing.T) {
	x, mask := marketFixture(1200)
	o := goldenOptions()
	originalX, originalMask := marketFixture(1200) // Independent copy of the actual input fixture.
	full := mustDetect(t, x, mask, o)
	for i := range x {
		if math.Float64bits(x[i]) != math.Float64bits(originalX[i]) || mask[i] != originalMask[i] {
			t.Fatalf("input mutated row %d", i)
		}
	}
	prefix := mustDetect(t, x[:500], mask[:500], o)
	if len(full) < len(prefix) {
		t.Fatal("lost prefix")
	}
	assertEvents(t, full[:len(prefix)], prefix)
	for i := 500; i < len(x); i++ {
		x[i] = 10
		mask[i] = true
	}
	changed := mustDetect(t, x, mask, o)
	assertEvents(t, changed[:len(prefix)], prefix)
	before := math.Float64bits(x[0])
	if len(full) > 0 {
		full[0].Score = 999
	}
	if math.Float64bits(x[0]) != before {
		t.Fatal("input mutated")
	}
	fresh := mustDetect(t, originalX, originalMask, o)
	if len(fresh) == 0 {
		t.Fatal("fixture lacks alarms")
	}
	if fresh[0].Score == 999 {
		t.Fatal("mutating a prior result changed a fresh result")
	}
}

// TestCUSUM_ThresholdNeighbors checks the representable values immediately below, at, and above the inclusive threshold.
func TestCUSUM_ThresholdNeighbors(t *testing.T) {
	const h = 1.0
	for _, sign := range []float64{1, -1} {
		side := cusum.Up
		if sign < 0 {
			side = cusum.Down
		}
		for _, v := range []float64{math.Nextafter(h, 0), h, math.Nextafter(h, 2)} {
			s := newStream(t, cusum.Options{Scale: 1, Threshold: h})
			e, ok, err := s.Push(sign*v, true)
			mustErrorIs(t, err, nil)
			if v >= h {
				if !ok || !equalEvent(e, cusum.Event{Index: 0, Side: side, Score: v}) {
					t.Fatal(v, e, ok)
				}
			} else if ok || e != (cusum.Event{}) {
				t.Fatal("premature crossing", v, e)
			}
		}
	}
}
