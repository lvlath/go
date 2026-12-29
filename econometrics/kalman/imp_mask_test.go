// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package kalman_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
	"github.com/lvlath/go/numeric/matrix"
)

func TestMissingTransition(t *testing.T) {
	s := start(t, 0, []float64{1}, []float64{.5})
	f := scalarFrame(1, 999, false)
	f.F[0] = 2
	f.NoiseFactor[0] = 1
	f.Shift[0] = -1
	r := step(t, s, f)
	if r.Updated || r.Condition1 != 0 || r.Observed != nil || r.Innovation != nil || r.InnovationCovariance != nil || r.Gain != nil {
		t.Fatal("missing-channel diagnostics")
	}
	sameState(t, prior(t, r), posterior(t, r))
	cp := snapshot(t, posterior(t, r))
	vector(t, cp.Mean, []float64{1})
	vector(t, cp.Covariance, []float64{3})
	r = step(t, posterior(t, r), scalarFrame(2, 0, true))
	cp = snapshot(t, posterior(t, r))
	vector(t, cp.Mean, []float64{.25})
	vector(t, cp.Covariance, []float64{.75})
	if !r.Updated {
		t.Fatal("measured zero not assimilated")
	}
}

func TestCorrelatedMask(t *testing.T) {
	s := start(t, 0, []float64{0}, []float64{1})
	f := scalarFrame(1, 3, true)
	f.H = []float64{1, 1}
	f.R = []float64{2, 1, 1, 2}
	f.Z = []float64{3, 3}
	f.Valid = []bool{true, true}
	r := step(t, s, f)
	vector(t, r.Gain, []float64{.2, .2})
	vector(t, r.InnovationCovariance, []float64{3, 2, 2, 3})
	cp := snapshot(t, posterior(t, r))
	vector(t, cp.Mean, []float64{1.2})
	vector(t, cp.Covariance, []float64{.6})
	f.Valid[0] = false
	r = step(t, s, f)
	if len(r.Observed) != 1 || r.Observed[0] != 1 {
		t.Fatal("wrong original channel index")
	}
	vector(t, r.Gain, []float64{1.0 / 3})
	cp = snapshot(t, posterior(t, r))
	vector(t, cp.Mean, []float64{1})
	vector(t, cp.Covariance, []float64{2.0 / 3})
	f.Z[0] = math.MaxFloat64
	sameResult(t, r, step(t, s, f))
	f.Z[0] = math.NaN()
	bad, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrNaNInf)
	if bad != nil {
		t.Fatal("masked NaN accepted")
	}
	f.Z[0] = 0
	f.Valid[1] = false
	f.R = []float64{2, 3, 3, 2}
	bad, err = kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrCovariance)
	mustErrorIs(t, err, matrix.ErrNotPositiveDefinite)
	if bad != nil {
		t.Fatal("full R skipped")
	}
}

func TestChannelPermutationAndZeroGain(t *testing.T) {
	s := start(t, 0, []float64{.5, -.25}, []float64{2, .25, .25, 1})
	f := denseFrame(1, 2, 3, 3)
	f.H = []float64{1, .5, -.5, 1, 1, -1}
	f.R = []float64{2, .2, .3, .2, 1, .1, .3, .1, 3}
	f.Valid = []bool{true, false, true}
	r := step(t, s, f)
	perm := []int{2, 0, 1}
	g := denseFrame(1, 2, 3, 3)
	for i, a := range perm {
		g.Z[i], g.Valid[i] = f.Z[a], f.Valid[a]
		copy(g.H[i*2:i*2+2], f.H[a*2:a*2+2])
		for j, b := range perm {
			g.R[i*3+j] = f.R[a*3+b]
		}
	}
	rr := step(t, s, g)
	a, b := snapshot(t, posterior(t, r)), snapshot(t, posterior(t, rr))
	vector(t, a.Mean, b.Mean)
	vector(t, a.Covariance, b.Covariance)
	for i := range f.H {
		f.H[i] = 0
	}
	r = step(t, s, f)
	if !r.Updated {
		t.Fatal("zero gain still processes measurement")
	}
	vector(t, r.Gain, make([]float64, len(r.Gain)))
	sameState(t, prior(t, r), posterior(t, r))
}

// pollContext cancels deterministically after a caller-selected Err poll.
// No wall-clock timeout or scheduler-dependent goroutine is involved.
type pollContext struct {
	context.Context
	remaining int
	calls     int
	done      chan struct{}
}

// newPollContext creates a logical cancellation schedule with a real Done channel.
func newPollContext(n int) *pollContext {
	return &pollContext{Context: context.Background(), remaining: n, done: make(chan struct{})}
}

// Done closes at the same deterministic poll at which Err first becomes non-nil.
func (c *pollContext) Done() <-chan struct{} { return c.done }

// Err counts logical polls and never reopens an already cancelled context.
func (c *pollContext) Err() error {
	c.calls++
	if c.remaining > 0 {
		c.remaining--
		if c.remaining == 0 {
			close(c.done)
		}
	}
	if c.remaining == 0 {
		return context.Canceled
	}
	return nil
}

func TestCancellationAtEveryPoll(t *testing.T) {
	s := start(t, 0, []float64{.25}, []float64{1})
	f := scalarFrame(1, 2, true)
	base := step(t, s, f)
	probe := newPollContext(100000)
	if _, err := kalman.Step(probe, s, f); err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= probe.calls; n++ {
		c := newPollContext(n)
		r, err := kalman.Step(c, s, f)
		if !errors.Is(err, context.Canceled) || r != nil {
			t.Fatalf("poll %d/%d: %v", n, probe.calls, err)
		}
	}
	sameResult(t, base, step(t, s, f))
	in := *snapshot(t, s)
	probe = newPollContext(100000)
	if _, err := kalman.Start(probe, in); err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= probe.calls; n++ {
		v, err := kalman.Start(newPollContext(n), in)
		mustErrorIs(t, err, context.Canceled)
		if v != nil {
			t.Fatal("partial Start")
		}
	}
}

func TestCancellationInDenseArithmetic(t *testing.T) {
	s := start(t, 0, make([]float64, 6), diagonal(6, 1))
	f := denseFrame(1, 6, 3, 3)
	probe := newPollContext(100000)
	if _, err := kalman.Step(probe, s, f); err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= probe.calls; n++ {
		r, err := kalman.Step(newPollContext(n), s, f)
		mustErrorIs(t, err, context.Canceled)
		if r != nil {
			t.Fatal("partial dense Step")
		}
	}
}

// TestCancellationDuringValidation cancels on the first scalar work poll in
// large valid payloads, before any matrix allocation or factorization.
func TestCancellationDuringValidation(t *testing.T) {
	const d = kalman.MaxStateDim
	in := kalman.Initial{Index: 0, Mean: make([]float64, d), Covariance: diagonal(d, 1)}
	c := newPollContext(2)
	s, err := kalman.Start(c, in)
	mustErrorIs(t, err, context.Canceled)
	if s != nil {
		t.Fatal("partial initialization")
	}
	s = start(t, 0, in.Mean, in.Covariance)
	f := denseFrame(1, d, kalman.MaxObsDim, kalman.MaxObsDim)
	r, err := kalman.Step(newPollContext(2), s, f)
	mustErrorIs(t, err, context.Canceled)
	if r != nil {
		t.Fatal("partial frame")
	}
}

// TestCancellationWithRangeReplay uses a dense transition whose mean contains
// many underflowed products, exercising cancellation in rational replay as
// well as in the ordinary and dependency paths.
func TestCancellationWithRangeReplay(t *testing.T) {
	const d = 9
	x := make([]float64, d)
	for i := range x {
		x[i] = math.SmallestNonzeroFloat64
	}
	s := start(t, 0, x, diagonal(d, 1))
	f := denseFrame(1, d, 1, 0)
	for i := 0; i < d; i++ {
		for j := 0; j < d; j++ {
			if i != j {
				f.F[i*d+j] = .5
			}
		}
	}
	probe := newPollContext(100000)
	if _, err := kalman.Step(probe, s, f); err != nil {
		t.Fatal(err)
	}
	// Exhaust every logical cancellation boundary; no wall-clock races.
	for n := 1; n <= probe.calls; n++ {
		r, err := kalman.Step(newPollContext(n), s, f)
		mustErrorIs(t, err, context.Canceled)
		if r != nil {
			t.Fatal("partial range replay")
		}
	}
}
