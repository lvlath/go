// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"github.com/lvlath/go/ml/isotonic"
	"math"
	"sync"
	"testing"
)

func TestMaxRange(t *testing.T) {
	f := fit(t, []isotonic.Observation{obs(-math.MaxFloat64, 0, 1), obs(math.MaxFloat64, 1, 1)})
	p, e := f.Predict(0, isotonic.Linear, isotonic.Clamp)
	if e != nil || p.Probability != .5 {
		t.Fatal(p, e)
	}
}
func TestPolicies(t *testing.T) {
	f := fit(t, []isotonic.Observation{obs(1, 0, 1), obs(2, 1, 1), obs(3, 0, 1), obs(4, 1, 1)})
	for _, tc := range []struct {
		s    float64
		m    isotonic.Interpolation
		q    float64
		l, u int
		o    bool
	}{{2.5, isotonic.Linear, .5, 1, 1, false}, {2.5, isotonic.StepLeft, .5, 1, 1, false}, {3.5, isotonic.Linear, .75, 1, 2, false}, {3.5, isotonic.StepLeft, .5, 1, 2, false}, {4.1, isotonic.Linear, 1, 2, 2, true}, {0, isotonic.Linear, 0, 0, 0, true}} {
		p, e := f.Predict(tc.s, tc.m, isotonic.Clamp)
		if e != nil || *p != (isotonic.PredictionResult{Probability: tc.q, LowerBlock: tc.l, UpperBlock: tc.u, Outside: tc.o}) {
			t.Fatal(p, e, tc)
		}
	}
	for _, tc := range []struct {
		s float64
		m isotonic.Interpolation
		b isotonic.Boundary
		e error
	}{{math.NaN(), 0, 0, isotonic.ErrPolicy}, {0, isotonic.Linear, 0, isotonic.ErrPolicy}, {math.Inf(1), isotonic.Linear, isotonic.Clamp, isotonic.ErrNaNInf}, {5, isotonic.Linear, isotonic.Reject, isotonic.ErrOutOfRange}} {
		p, e := f.Predict(tc.s, tc.m, tc.b)
		checkErr(t, e, tc.e)
		if !p.IsNil() {
			t.Fatal(p)
		}
	}
	for _, z := range []*isotonic.FitResult{nil, {}} {
		b, e := z.Blocks()
		checkErr(t, e, isotonic.ErrNilResult)
		if b != nil {
			t.Fatal(b)
		}
		p, e := z.Predict(math.NaN(), 0, 0)
		checkErr(t, e, isotonic.ErrNilResult)
		if p != nil {
			t.Fatal(p)
		}
	}
}
func TestSignedZero(t *testing.T) {
	z := math.Copysign(0, -1)
	r := []isotonic.Observation{obs(z, 0, 1), obs(0, 0, 1), obs(math.Nextafter(0, 1), 1, 1)}
	f := fit(t, r)
	b := blocks(t, f)
	if len(b) != 2 || math.Signbit(b[0].Low) || !math.Signbit(r[0].Score) {
		t.Fatal(b, r)
	}
	for _, y := range []uint8{0, 1} {
		g := fit(t, []isotonic.Observation{obs(-1, y, 1), obs(1, y, 1)})
		p, e := g.Predict(0, isotonic.Linear, isotonic.Reject)
		if e != nil || p.Probability != float64(y) || p.Outside {
			t.Fatal(p, e)
		}
	}
}
func TestConcurrent(t *testing.T) {
	f := fit(t, []isotonic.Observation{obs(-1, 0, 1), obs(1, 1, 1)})
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				p, e := f.Predict(0, isotonic.Linear, isotonic.Clamp)
				if e != nil || p.Probability != .5 {
					t.Error(p, e)
					return
				}
				b, e := f.Blocks()
				if e != nil {
					t.Error(e)
					return
				}
				b[0].Total = 0
			}
		}()
	}
	wg.Wait()
}
