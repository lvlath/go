// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package competingrisk_test

import (
	"context"
	"errors"
	cr "github.com/lvlath/go/evaluation/competingrisk"
	"math"
	"sync"
	"testing"
)

func golden() []cr.Subject {
	return []cr.Subject{row(1, cr.First), row(1, cr.Censor), row(2, cr.Second), row(3, cr.First), row(4, cr.Censor)}
}
func TestEventBeforeCensor(t *testing.T) {
	c := estimate(t, golden())
	want := []cr.Point{{Time: 1, AtRisk: 5, FirstCount: 1, Censored: 1, Survival: 4.0 / 5, FirstCIF: 1.0 / 5}, {Time: 2, AtRisk: 3, SecondCount: 1, Survival: 8.0 / 15, FirstCIF: 1.0 / 5, SecondCIF: 4.0 / 15}, {Time: 3, AtRisk: 2, FirstCount: 1, Survival: 4.0 / 15, FirstCIF: 7.0 / 15, SecondCIF: 4.0 / 15}, {Time: 4, AtRisk: 1, Censored: 1, Survival: 4.0 / 15, FirstCIF: 7.0 / 15, SecondCIF: 4.0 / 15}}
	for i, p := range want {
		compare(t, c.Points[i], p)
	}
	for _, x := range []int64{0, 1, 4} {
		p, ok := c.At(x)
		if !ok || p.Time != x {
			t.Fatal(p, ok)
		}
	}
	if p, ok := c.At(5); ok || p != (cr.Point{}) {
		t.Fatal(p)
	}
}
func TestAllTied(t *testing.T) {
	p := estimate(t, []cr.Subject{row(1, cr.First), row(1, cr.Second), row(1, cr.Censor)}).Points[0]
	closeTo(t, p.Survival, 1.0/3)
	closeTo(t, p.FirstCIF, 1.0/3)
	closeTo(t, p.SecondCIF, 1.0/3)
}
func TestSwapCauses(t *testing.T) {
	r := golden()
	a := estimate(t, r)
	for i := range r {
		switch r[i].Cause {
		case cr.First:
			r[i].Cause = cr.Second
		case cr.Second:
			r[i].Cause = cr.First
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
func TestAllCensored(t *testing.T) {
	c := estimate(t, []cr.Subject{row(0, cr.Censor), row(5, cr.Censor)})
	for _, p := range c.Points {
		if p.Survival != 1 || p.FirstCIF != 0 || p.SecondCIF != 0 || p.Censored != 1 {
			t.Fatal(p)
		}
	}
}
func TestZeroFollowUp(t *testing.T) {
	c := estimate(t, []cr.Subject{row(0, cr.Censor), row(0, cr.First)})
	p, ok := c.At(0)
	if !ok || p.AtRisk != 2 || p.FirstCIF != .5 {
		t.Fatal(p)
	}
}
func TestBeyondSupport(t *testing.T) {
	c := estimate(t, []cr.Subject{row(2, cr.First), row(5, cr.Second)})
	for _, x := range []int64{-1, 6} {
		if p, ok := c.At(x); ok || p != (cr.Point{}) {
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
func TestNilCurve(t *testing.T) {
	var c *cr.CurveResult
	if !c.IsNil() || (&cr.CurveResult{}).IsNil() {
		t.Fatal("nil identity")
	}
	for _, x := range []*cr.CurveResult{c, {}} {
		if p, ok := x.At(0); ok || p != (cr.Point{}) {
			t.Fatal(p)
		}
	}
}
func TestMalformed(t *testing.T) {
	ctx := context.Background()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	for _, v := range []struct {
		ctx   context.Context
		rows  []cr.Subject
		limit int
		err   error
	}{{nil, nil, 0, cr.ErrNilContext}, {cancelled, nil, 0, context.Canceled}, {ctx, nil, 0, cr.ErrBudget}, {ctx, nil, 10000001, cr.ErrBudget}, {ctx, nil, 1, cr.ErrEmpty}, {ctx, golden(), 1, cr.ErrBudget}, {ctx, []cr.Subject{row(-1, 0)}, 1, cr.ErrTime}, {ctx, []cr.Subject{row(2, 4), row(-1, 0)}, 2, cr.ErrCause}} {
		c, e := cr.Estimate(v.ctx, v.rows, v.limit)
		if c != nil || !errors.Is(e, v.err) {
			t.Fatal(c, e, v.err)
		}
	}
}

type cancelPoll struct {
	context.Context
	calls, at int
}

func (c *cancelPoll) Err() error {
	c.calls++
	if c.calls >= c.at {
		return context.Canceled
	}
	return nil
}
func TestCancelInsideGroup(t *testing.T) {
	r := make([]cr.Subject, 1024)
	for i := range r {
		r[i] = row(1, cr.First)
	}
	for k := 1; k <= 19; k++ {
		ctx := &cancelPoll{Context: context.Background(), at: k}
		c, e := cr.Estimate(ctx, r, len(r))
		if c != nil || !errors.Is(e, context.Canceled) {
			t.Fatalf("poll %d: %v %v", k, c, e)
		}
	}
}
func TestSourceMutation(t *testing.T) {
	r := golden()
	c := estimate(t, r)
	r[0] = row(99, cr.Second)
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
func TestLimits(t *testing.T) {
	for _, n := range []int{-1, 10000001} {
		if !errors.Is(cr.TestBudget(n, 10000000), cr.ErrBudget) {
			t.Fatal(n)
		}
	}
	if cr.TestBudget(10000000, 10000000) != nil {
		t.Fatal("valid budget")
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), -1, .5} {
		if !errors.Is(cr.TestNumeric(x, 0, 0, 1), cr.ErrNumeric) {
			t.Fatal(x)
		}
	}
	if !errors.Is(cr.TestNumeric(1, 0, 0, 0), cr.ErrNumeric) {
		t.Fatal("group count")
	}
	for _, p := range [][2]float64{{math.SmallestNonzeroFloat64, .5}, {-1, 1}, {math.MaxFloat64, 2}} {
		if _, e := cr.TestProduct(p[0], p[1]); !errors.Is(e, cr.ErrNumeric) {
			t.Fatal(p, e)
		}
	}
}

// Every ordered tuple is visited, not merely one sorted representative.
func TestRationalOracle(t *testing.T) {
	for n := 1; n <= 6; n++ {
		r := make([]cr.Subject, n)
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
				for k := cr.First; k <= cr.Censor; k++ {
					r[i] = row(d, k)
					visit(i + 1)
				}
			}
		}
		visit(0)
	}
}
func TestInternalInvariant(t *testing.T) {
	ctx := context.Background()
	if _, _, e := cr.TestGroup(ctx, []cr.Subject{row(0, 0)}, 0); !errors.Is(e, cr.ErrNumeric) {
		t.Fatal(e)
	}
	if _, e := cr.TestBuild(ctx, []cr.Subject{row(0, 0)}, 1); !errors.Is(e, cr.ErrNumeric) {
		t.Fatal(e)
	}
}
func TestPayloadLimit(t *testing.T) {
	if !errors.Is(cr.TestPayload(2, 159), cr.ErrBudget) || cr.TestPayload(2, 160) != nil {
		t.Fatal("payload boundary")
	}
}
