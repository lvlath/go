// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package kalman_test

import (
	"context"
	"math"
	"sync"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
)

func TestSplitAndSuffix(t *testing.T) {
	const count = 1000
	seed := start(t, -1, []float64{.4, -.1}, []float64{1, .125, .125, .5})
	frames := make([]kalman.Frame, count)
	baseline := make([]*kalman.Result, count)
	s := seed
	for i := range frames {
		f := denseFrame(int64(i), 2, 3, i%4)
		f.F = []float64{1, .05, 0, .98}
		f.Z[0] = float64(i%17-8) / 10
		frames[i] = f
		baseline[i] = step(t, s, f)
		s = posterior(t, baseline[i])
	}
	for _, cut := range []int{0, 1, 511, 999} {
		s = seed
		if cut > 0 {
			s = posterior(t, baseline[cut-1])
		}
		cp := snapshot(t, s)
		s = start(t, cp.Index, cp.Mean, cp.Covariance)
		for i := cut; i < count; i++ {
			r := step(t, s, frames[i])
			sameResult(t, r, baseline[i])
			s = posterior(t, r)
		}
	}
	// Replay the entire prefix before perturbing only later observations.
	s = seed
	for i, f := range frames {
		if i >= 512 {
			f.Z = append([]float64(nil), f.Z...)
			f.Z[0] += 7
		}
		r := step(t, s, f)
		if i < 512 {
			sameResult(t, r, baseline[i])
		}
		s = posterior(t, r)
	}
}

func TestOwnershipAndNilability(t *testing.T) {
	var s *kalman.State
	var r *kalman.Result
	var init *kalman.Initial
	for _, v := range []interface{ IsNil() bool }{s, r, init} {
		if !v.IsNil() {
			t.Fatal("typed nil not detected")
		}
	}
	for _, v := range []interface{ IsNil() bool }{&kalman.State{}, &kalman.Result{}, &kalman.Initial{}} {
		if v.IsNil() {
			t.Fatal("allocated pointer is not nil")
		}
	}
	for _, state := range []*kalman.State{nil, {}} {
		v, err := state.Snapshot()
		mustErrorIs(t, err, kalman.ErrNilState)
		if v != nil {
			t.Fatal("partial snapshot")
		}
	}
	for _, result := range []*kalman.Result{nil, {}} {
		a, err := result.Prior()
		mustErrorIs(t, err, kalman.ErrNilResult)
		b, err := result.Posterior()
		mustErrorIs(t, err, kalman.ErrNilResult)
		if a != nil || b != nil {
			t.Fatal("partial state")
		}
	}
	x, p := []float64{1}, []float64{2}
	s = start(t, -1, x, p)
	x[0], p[0] = 9, 9
	cp := snapshot(t, s)
	vector(t, cp.Mean, []float64{1})
	vector(t, cp.Covariance, []float64{2})
	cp.Mean[0] = 99
	cp.Covariance[0] = 99
	f := scalarFrame(0, 2, true)
	r = step(t, s, f)
	control := step(t, s, f)
	f.F[0], f.H[0], f.Z[0], f.R[0] = 8, 8, 8, 8
	r.Gain[0], r.Innovation[0], r.InnovationCovariance[0], r.Observed[0] = 9, 9, 9, 9
	sameState(t, posterior(t, r), posterior(t, control))
	sameState(t, prior(t, r), prior(t, control))
	vector(t, snapshot(t, s).Mean, []float64{1})
	a, err := kalman.Advance(context.Background(), s, scalarFrame(0, 2, true))
	if err != nil {
		t.Fatal(err)
	}
	sameState(t, a, posterior(t, control))
	a, err = kalman.Advance(context.Background(), s, scalarFrame(1, 2, true))
	mustErrorIs(t, err, kalman.ErrSequence)
	if a != nil {
		t.Fatal("partial advance")
	}
}

func TestAdmissionPrecedence(t *testing.T) {
	ctx := context.Background()
	c, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		ctx  context.Context
		in   kalman.Initial
		want error
	}{
		{nil, kalman.Initial{}, kalman.ErrNilContext}, {c, kalman.Initial{}, context.Canceled}, {ctx, kalman.Initial{}, kalman.ErrBadShape},
		{ctx, kalman.Initial{Mean: make([]float64, 65)}, kalman.ErrResource}, {ctx, kalman.Initial{Mean: []float64{math.NaN()}}, kalman.ErrBadShape},
		{ctx, kalman.Initial{Mean: []float64{math.NaN()}, Covariance: []float64{-1}}, kalman.ErrNaNInf},
		{ctx, kalman.Initial{Mean: []float64{0}, Covariance: []float64{math.Inf(1)}}, kalman.ErrNaNInf},
	} {
		s, err := kalman.Start(tc.ctx, tc.in)
		mustErrorIs(t, err, tc.want)
		if s != nil {
			t.Fatal("partial Start")
		}
	}
	s := start(t, 0, []float64{0}, []float64{1})
	before := start(t, 0, []float64{0}, []float64{1})
	maxN := start(t, math.MaxInt64, []float64{0}, []float64{1})
	for _, tc := range []struct {
		ctx  context.Context
		s    *kalman.State
		f    kalman.Frame
		want error
	}{
		{nil, nil, kalman.Frame{}, kalman.ErrNilContext}, {c, nil, kalman.Frame{}, context.Canceled}, {ctx, nil, kalman.Frame{}, kalman.ErrNilState}, {ctx, &kalman.State{}, kalman.Frame{}, kalman.ErrNilState}, {ctx, maxN, kalman.Frame{Index: math.MinInt64}, kalman.ErrSequence}, {ctx, s, kalman.Frame{}, kalman.ErrSequence}, {ctx, s, kalman.Frame{Index: 1}, kalman.ErrBadShape}, {ctx, s, kalman.Frame{Index: 1, Z: make([]float64, 33)}, kalman.ErrResource},
	} {
		r, err := kalman.Step(tc.ctx, tc.s, tc.f)
		mustErrorIs(t, err, tc.want)
		if r != nil {
			t.Fatal("partial Step")
		}
	}
	// Every malformed field is rejected before reading numeric payloads.
	for i := 0; i < 7; i++ {
		f := scalarFrame(1, 0, true)
		f.F[0] = math.NaN()
		switch i {
		case 0:
			f.F = nil
		case 1:
			f.Shift = nil
		case 2:
			f.NoiseFactor = nil
		case 3:
			f.H = nil
		case 4:
			f.R = nil
		case 5:
			f.Z = nil
		case 6:
			f.Valid = nil
		}
		r, err := kalman.Step(ctx, s, f)
		mustErrorIs(t, err, kalman.ErrBadShape)
		if r != nil {
			t.Fatal("partial shape error")
		}
	}
	for i := 0; i < 6; i++ {
		f := scalarFrame(1, 0, false)
		fields := [][]float64{f.F, f.Shift, f.NoiseFactor, f.H, f.R, f.Z}
		fields[i][0] = math.Inf(-1)
		r, err := kalman.Step(ctx, s, f)
		mustErrorIs(t, err, kalman.ErrNaNInf)
		if r != nil {
			t.Fatal("partial finite error")
		}
	}
	sameState(t, s, before)
	sameResult(t, step(t, s, scalarFrame(1, 0, true)), step(t, before, scalarFrame(1, 0, true)))
}

func TestConcurrentIndependentSteps(t *testing.T) {
	s := start(t, 0, []float64{0}, []float64{1})
	f := scalarFrame(1, 2, true)
	want := step(t, s, f)
	type outcome struct {
		r   *kalman.Result
		err error
	}
	out := make(chan outcome, 16)
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); r, err := kalman.Step(context.Background(), s, f); out <- outcome{r, err} }()
	}
	wg.Wait()
	close(out)
	for v := range out {
		if v.err != nil {
			t.Fatal(v.err)
		}
		sameResult(t, v.r, want)
	}
}

// FuzzFrameShape rejects malformed lengths without panicking or publishing data.
func FuzzFrameShape(f *testing.F) {
	f.Add(1, 1, 1)
	f.Add(0, 0, 0)
	f.Add(3, 2, 5)
	f.Fuzz(func(t *testing.T, a, b, c int) {
		bounded := func(v int) int { return int(uint(v) % 70) }
		s := start(t, 0, []float64{0}, []float64{1})
		frame := scalarFrame(1, 0, true)
		frame.F = make([]float64, bounded(a))
		frame.Z = make([]float64, bounded(b))
		frame.Valid = make([]bool, bounded(c))
		r, err := kalman.Step(context.Background(), s, frame)
		if err == nil {
			if r == nil {
				t.Fatal("missing result")
			}
		} else if r != nil {
			t.Fatal("partial result")
		}
	})
}
