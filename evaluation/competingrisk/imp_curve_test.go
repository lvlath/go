// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk_test verifies the public cohort contract with typed assertions.
// Numerical reference arithmetic is independent of the production recurrence.
package competingrisk_test

import (
	"context"
	"errors"
	"math"
	"sync"
	"testing"

	"github.com/lvlath/go/evaluation/competingrisk"
)

// golden returns the five-subject rational reference in original input order.
func golden() []competingrisk.Subject {
	return []competingrisk.Subject{row(1, competingrisk.First), row(1, competingrisk.Censor), row(2, competingrisk.Second), row(3, competingrisk.First), row(4, competingrisk.Censor)}
}

// TestEventBeforeCensor checks the full golden trajectory and the support boundaries.
func TestEventBeforeCensor(t *testing.T) {
	c := estimate(t, golden())
	want := []competingrisk.Point{{Time: 1, AtRisk: 5, FirstCount: 1, Censored: 1, Survival: 4.0 / 5, FirstCIF: 1.0 / 5}, {Time: 2, AtRisk: 3, SecondCount: 1, Survival: 8.0 / 15, FirstCIF: 1.0 / 5, SecondCIF: 4.0 / 15}, {Time: 3, AtRisk: 2, FirstCount: 1, Survival: 4.0 / 15, FirstCIF: 7.0 / 15, SecondCIF: 4.0 / 15}, {Time: 4, AtRisk: 1, Censored: 1, Survival: 4.0 / 15, FirstCIF: 7.0 / 15, SecondCIF: 4.0 / 15}}
	for i, p := range want {
		compare(t, c.Points[i], p)
	}
	for _, x := range []int64{0, 1, 4} {
		p, ok := c.At(x)
		if !ok || p.Time != x {
			t.Fatal(p, ok)
		}
	}
	if p, ok := c.At(5); ok || p != (competingrisk.Point{}) {
		t.Fatal(p)
	}
}

// TestAllTied checks simultaneous events and inclusive censoring against a common denominator.
func TestAllTied(t *testing.T) {
	p := estimate(t, []competingrisk.Subject{row(1, competingrisk.First), row(1, competingrisk.Second), row(1, competingrisk.Censor)}).Points[0]
	closeTo(t, p.Survival, 1.0/3)
	closeTo(t, p.FirstCIF, 1.0/3)
	closeTo(t, p.SecondCIF, 1.0/3)
}

// TestSwapCauses requires exact symmetry of both independently accumulated CIFs.
func TestSwapCauses(t *testing.T) {
	r := golden()
	a := estimate(t, r)
	for i := range r {
		switch r[i].Cause {
		case competingrisk.First:
			r[i].Cause = competingrisk.Second
		case competingrisk.Second:
			r[i].Cause = competingrisk.First
		}
	}
	b := estimate(t, r)
	for i, p := range a.Points {
		q := b.Points[i]
		if p.FirstCIF != q.SecondCIF || p.SecondCIF != q.FirstCIF || p.Survival != q.Survival {
			t.Fatal(p, q)
		}
	}
}

// TestAllCensored protects survival and explicit censor-only groups.
func TestAllCensored(t *testing.T) {
	c := estimate(t, []competingrisk.Subject{row(0, competingrisk.Censor), row(5, competingrisk.Censor)})
	for _, p := range c.Points {
		if p.Survival != 1 || p.FirstCIF != 0 || p.SecondCIF != 0 || p.Censored != 1 {
			t.Fatal(p)
		}
	}
}

// TestZeroFollowUp checks that duration zero is a real group.
func TestZeroFollowUp(t *testing.T) {
	c := estimate(t, []competingrisk.Subject{row(0, competingrisk.Censor), row(0, competingrisk.First)})
	p, ok := c.At(0)
	if !ok || p.AtRisk != 2 || p.FirstCIF != .5 {
		t.Fatal(p)
	}
}

// TestBeyondSupport rejects extrapolation even after complete absorption.
func TestBeyondSupport(t *testing.T) {
	c := estimate(t, []competingrisk.Subject{row(2, competingrisk.First), row(5, competingrisk.Second)})
	for _, x := range []int64{-1, 6} {
		if p, ok := c.At(x); ok || p != (competingrisk.Point{}) {
			t.Fatal(p)
		}
	}
	p, ok := c.At(3)
	if !ok || p.Time != 2 {
		t.Fatal(p)
	}
	if math.Float64bits(c.Points[1].Survival) != 0 {
		t.Fatal("not positive zero")
	}
}

// TestNilCurve checks nil identity separately from query validity.
func TestNilCurve(t *testing.T) {
	var c *competingrisk.CurveResult
	if !c.IsNil() || (&competingrisk.CurveResult{}).IsNil() {
		t.Fatal("nil identity")
	}
	for _, x := range []*competingrisk.CurveResult{c, {}} {
		if p, ok := x.At(0); ok || p != (competingrisk.Point{}) {
			t.Fatal(p)
		}
	}
}

// TestMalformed checks error identity and public admission precedence.
func TestMalformed(t *testing.T) {
	ctx := context.Background()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	for _, v := range []struct {
		ctx   context.Context
		rows  []competingrisk.Subject
		limit int
		err   error
	}{{nil, nil, 0, competingrisk.ErrNilContext}, {cancelled, nil, 0, context.Canceled}, {ctx, nil, 0, competingrisk.ErrBudget}, {ctx, nil, 10000001, competingrisk.ErrBudget}, {ctx, nil, 1, competingrisk.ErrEmpty}, {ctx, golden(), 1, competingrisk.ErrBudget}, {ctx, []competingrisk.Subject{row(-1, 0)}, 1, competingrisk.ErrTime}, {ctx, []competingrisk.Subject{row(2, 4), row(-1, 0)}, 2, competingrisk.ErrCause}} {
		c, e := competingrisk.Estimate(v.ctx, v.rows, v.limit)
		if c != nil || !errors.Is(e, v.err) {
			t.Fatal(c, e, v.err)
		}
	}
}

// cancelPoll simulates a context cancellation at a reproducible Err checkpoint.
type cancelPoll struct {
	context.Context
	calls, at int
}

// Err changes monotonically from nil to Canceled at the selected logical poll.
func (c *cancelPoll) Err() error {
	c.calls++
	if c.calls >= c.at {
		return context.Canceled
	}
	return nil
}

// TestCancelInsideGroup injects cancellation at successive logical checkpoints without timers.
func TestCancelInsideGroup(t *testing.T) {
	r := make([]competingrisk.Subject, 1024)
	for i := range r {
		r[i] = row(1, competingrisk.First)
	}
	for k := 1; k <= 19; k++ {
		ctx := &cancelPoll{Context: context.Background(), at: k}
		c, e := competingrisk.Estimate(ctx, r, len(r))
		if c != nil || !errors.Is(e, context.Canceled) {
			t.Fatalf("poll %d: %v %v", k, c, e)
		}
	}
}

// TestSourceMutation checks result ownership and concurrent read-only queries.
func TestSourceMutation(t *testing.T) {
	r := golden()
	c := estimate(t, r)
	r[0] = row(99, competingrisk.Second)
	if c.Points[0].Time != 1 {
		t.Fatal(c)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				if p, ok := c.At(4); !ok || p.Time != 4 {
					t.Error(p)
				}
			}
		}()
	}
	wg.Wait()
}

// TestLimits checks internal numeric and row-count guards without large allocations.
func TestLimits(t *testing.T) {
	for _, n := range []int{-1, 10000001} {
		if !errors.Is(competingrisk.TestBudget(n, 10000000), competingrisk.ErrBudget) {
			t.Fatal(n)
		}
	}
	if competingrisk.TestBudget(10000000, 10000000) != nil {
		t.Fatal("valid budget")
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), -1, .5} {
		if !errors.Is(competingrisk.TestNumeric(x, 0, 0, 1), competingrisk.ErrNumeric) {
			t.Fatal(x)
		}
	}
	if !errors.Is(competingrisk.TestNumeric(1, 0, 0, 0), competingrisk.ErrNumeric) {
		t.Fatal("group count")
	}
	for _, p := range [][2]float64{{math.SmallestNonzeroFloat64, .5}, {-1, 1}, {math.MaxFloat64, 2}} {
		if _, e := competingrisk.TestProduct(p[0], p[1]); !errors.Is(e, competingrisk.ErrNumeric) {
			t.Fatal(p, e)
		}
	}
}

// Every ordered tuple is visited, not merely one sorted representative.
func TestRationalOracle(t *testing.T) {
	for n := 1; n <= 6; n++ {
		r := make([]competingrisk.Subject, n)
		var visit func(int)
		visit = func(i int) {
			if i == n {
				c := estimate(t, r)
				w := oracle(r)
				if len(c.Points) != len(w) {
					t.Fatal("length")
				}
				for j, p := range w {
					compare(t, c.Points[j], p)
				}
				return
			}
			for d := int64(0); d < 3; d++ {
				for k := competingrisk.First; k <= competingrisk.Censor; k++ {
					r[i] = row(d, k)
					visit(i + 1)
				}
			}
		}
		visit(0)
	}
}

// TestInternalInvariant checks error propagation from malformed private grouping.
func TestInternalInvariant(t *testing.T) {
	ctx := context.Background()
	if _, _, e := competingrisk.TestGroup(ctx, []competingrisk.Subject{row(0, 0)}, 0); !errors.Is(e, competingrisk.ErrNumeric) {
		t.Fatal(e)
	}
	if _, e := competingrisk.TestBuild(ctx, []competingrisk.Subject{row(0, 0)}, 1); !errors.Is(e, competingrisk.ErrNumeric) {
		t.Fatal(e)
	}
}

// TestPayloadLimit checks the exact conservative byte-capacity boundary.
func TestPayloadLimit(t *testing.T) {
	if !errors.Is(competingrisk.TestPayload(2, 159), competingrisk.ErrBudget) || competingrisk.TestPayload(2, 160) != nil {
		t.Fatal("payload boundary")
	}
}
