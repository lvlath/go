// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"math"
	"sync"
	"testing"

	"github.com/lvlath/go/ml/isotonic"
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

// TestRationalGapRounding compares probability bits with an independent barycentric
// oracle over extreme, subnormal, asymmetric and near-equal rational coordinates.
func TestRationalGapRounding(t *testing.T) {
	for _, interval := range [][3]float64{
		{-math.MaxFloat64, 0, math.MaxFloat64},
		{-math.MaxFloat64, math.Nextafter(math.MaxFloat64, 0), math.MaxFloat64},
		{-math.SmallestNonzeroFloat64, 0, math.SmallestNonzeroFloat64},
		{0, math.SmallestNonzeroFloat64, 1},
		{-1, math.Nextafter(-1, 0), 1},
		{1, math.Nextafter(1, 2), 2},
		{-1, .125, 2},
	} {
		l, s, r := interval[0], interval[1], interval[2]
		for _, counts := range [][4]uint64{{0, 7, 13, 13}, {1, 3, 2, 3}, {1234567890123, 4000000000000, 2345678901234, 4000000000001}, {1 << 40, (1 << 41) + 1, (1 << 40) + 1, (1 << 41) + 3}} {
			rows := make([]isotonic.Observation, 0, 4)
			for i, score := range []float64{l, r} {
				p, total := counts[2*i], counts[2*i+1]
				if p > 0 {
					rows = append(rows, obs(score, 1, p))
				}
				if p < total {
					rows = append(rows, obs(score, 0, total-p))
				}
			}
			f := fit(t, rows)
			bs := blocks(t, f)
			if len(bs) != 2 {
				t.Fatal(bs)
			}
			p, err := f.PredictLinear(s, isotonic.Reject)
			assertPrediction(t, p, err, isotonic.PredictionResult{Probability: gapOracle(s, bs[0], bs[1]), LowerBlock: 0, UpperBlock: 1})
		}
	}
}

// TestWrappersAndNilable protects wrapper identity, all policy errors, and typed-nil semantics.
func TestWrappersAndNilable(t *testing.T) {
	type nilable interface{ IsNil() bool }
	var missing *isotonic.FitResult
	var absent *isotonic.PredictionResult
	for _, v := range []nilable{missing, absent} {
		if !v.IsNil() {
			t.Fatal("typed nil")
		}
	}
	for _, v := range []nilable{&isotonic.FitResult{}, &isotonic.PredictionResult{}} {
		if v.IsNil() {
			t.Fatal("non-nil zero result")
		}
	}
	f := fit(t, []isotonic.Observation{obs(0, 0, 1), obs(2, 1, 1)})
	if f.IsNil() {
		t.Fatal("non-nil fit")
	}
	for _, model := range []*isotonic.FitResult{nil, {}, f} {
		for _, score := range []float64{math.Inf(-1), math.NaN(), -1, 0, 1, 2, 3} {
			for _, boundary := range []isotonic.Boundary{0, 77, isotonic.Reject, isotonic.Clamp} {
				for _, tc := range []struct {
					mode isotonic.Interpolation
					call func(float64, isotonic.Boundary) (*isotonic.PredictionResult, error)
				}{{isotonic.StepLeft, model.PredictStepLeft}, {isotonic.Linear, model.PredictLinear}} {
					want, e := model.Predict(score, tc.mode, boundary)
					got, err := tc.call(score, boundary)
					if e != nil {
						checkErr(t, err, e)
						if got != nil {
							t.Fatal(got)
						}
						continue
					}
					assertPrediction(t, got, err, *want)
					if got.IsNil() {
						t.Fatal("successful wrapper returned nil")
					}
					got.Probability = -1
					fresh, err := tc.call(score, boundary)
					assertPrediction(t, fresh, err, *want)
				}
			}
		}
	}
	p, e := f.Predict(0, 77, isotonic.Clamp)
	checkErr(t, e, isotonic.ErrPolicy)
	if p != nil {
		t.Fatal(p)
	}
}

// TestSingleKnotAndAdjacentEndpoints distinguishes exact endpoint ownership from clamping.
func TestSingleKnotAndAdjacentEndpoints(t *testing.T) {
	f := fit(t, []isotonic.Observation{obs(5, 0, 3), obs(5, 1, 1)})
	for _, s := range []float64{math.Nextafter(5, 0), 5, math.Nextafter(5, 6)} {
		p, e := f.PredictLinear(s, isotonic.Clamp)
		assertPrediction(t, p, e, isotonic.PredictionResult{Probability: .25, Outside: s != 5})
		if s != 5 {
			p, e = f.PredictStepLeft(s, isotonic.Reject)
			checkErr(t, e, isotonic.ErrOutOfRange)
			if p != nil {
				t.Fatal(p)
			}
		}
	}
	f = fit(t, []isotonic.Observation{obs(1, 0, 1), obs(math.Nextafter(1, 2), 1, 1)})
	p, e := f.PredictLinear(math.Nextafter(1, 2), isotonic.Reject)
	assertPrediction(t, p, e, isotonic.PredictionResult{Probability: 1, LowerBlock: 1, UpperBlock: 1})
}
