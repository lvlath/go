// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package kalman_test

import (
	"context"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
	"github.com/lvlath/go/numeric/matrix"
)

func TestScalarJoseph(t *testing.T) {
	s := start(t, -1, []float64{0}, []float64{1})
	x, p := big.NewRat(0, 1), big.NewRat(1, 1)
	for i := 0; i < 64; i++ {
		z := float64(i%7 - 3)
		if i == 0 {
			z = 2
		}
		if i == 1 {
			z = 0
		}
		r := step(t, s, scalarFrame(int64(i), z, true))
		k := new(big.Rat).Quo(p, new(big.Rat).Add(p, big.NewRat(1, 1)))
		x.Add(x, new(big.Rat).Mul(k, new(big.Rat).Sub(q(z), x)))
		p.Sub(p, new(big.Rat).Mul(k, p))
		xf, _ := x.Float64()
		pf, _ := p.Float64()
		kf, _ := k.Float64()
		s = posterior(t, r)
		cp := snapshot(t, s)
		near(t, cp.Mean[0], xf)
		near(t, cp.Covariance[0], pf)
		near(t, r.Gain[0], kf)
		if i == 0 {
			vector(t, r.Innovation, []float64{2})
			vector(t, r.InnovationCovariance, []float64{2})
		}
	}
}

func TestRationalBlockOracle(t *testing.T) {
	s := start(t, 0, []float64{.25, -.5, .125}, []float64{2, .25, 0, .25, 1, .125, 0, .125, .5})
	for i := 1; i <= 36; i++ {
		f := denseFrame(int64(i), 3, 3, i%4)
		f.F = []float64{1, .25, 0, 0, .875, .125, 0, 0, 1}
		f.Shift = []float64{.125, 0, -.0625}
		f.R = []float64{2, .25, .125, .25, 1, .125, .125, .125, 1}
		before := snapshot(t, s)
		r := step(t, s, f)
		base := snapshot(t, prior(t, r))
		px, pp := oraclePrediction(before.Mean, before.Covariance, f)
		vector(t, base.Mean, px)
		vector(t, base.Covariance, pp)
		x, p := oracleCondition(t, base, f)
		s = posterior(t, r)
		after := snapshot(t, s)
		vector(t, after.Mean, x)
		vector(t, after.Covariance, p)
		for a := 0; a < 3; a++ {
			for b := 0; b < a; b++ {
				if math.Float64bits(after.Covariance[a*3+b]) != math.Float64bits(after.Covariance[b*3+a]) {
					t.Fatal("asymmetry")
				}
			}
		}
	}
}

func TestRejectCovariance(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		p     []float64
		cause error
	}{{[]float64{1, 2, 2, 1}, matrix.ErrNotPositiveDefinite}, {[]float64{1, 0, 1, 1}, matrix.ErrAsymmetry}} {
		s, err := kalman.Start(ctx, kalman.Initial{Mean: []float64{0, 0}, Covariance: tc.p})
		mustErrorIs(t, err, kalman.ErrCovariance)
		mustErrorIs(t, err, tc.cause)
		if s != nil {
			t.Fatal("invalid covariance published")
		}
	}
	s := start(t, 0, []float64{0}, []float64{1})
	f := scalarFrame(1, 0, true)
	f.F[0] = 0
	r, err := kalman.Step(ctx, s, f)
	mustErrorIs(t, err, kalman.ErrCovariance)
	mustErrorIs(t, err, matrix.ErrNotPositiveDefinite)
	if r != nil {
		t.Fatal("rank loss")
	}
	g := denseFrame(1, 1, 2, 0)
	g.R = []float64{1, 1, 0, 1}
	r, err = kalman.Step(ctx, s, g)
	mustErrorIs(t, err, kalman.ErrCovariance)
	mustErrorIs(t, err, matrix.ErrAsymmetry)
	if r != nil {
		t.Fatal("asymmetric R")
	}
	g.Valid = []bool{true, true}
	g.H = []float64{0, 0}
	g.R = []float64{1, 0, 0, 1e-14}
	r, err = kalman.Step(ctx, s, g)
	mustErrorIs(t, err, kalman.ErrCondition)
	if r != nil {
		t.Fatal("ill-conditioned solve published")
	}
	sameState(t, s, start(t, 0, []float64{0}, []float64{1}))
}

func TestConditionNearBoundary(t *testing.T) {
	s := start(t, 0, []float64{0}, []float64{1})
	f := denseFrame(1, 1, 2, 2)
	f.H = []float64{0, 0}
	f.R = []float64{1, 0, 0, 1.0001e-12}
	r := step(t, s, f)
	if r.Condition1 > kalman.MaxCondition1 || !r.Updated {
		t.Fatal("condition admission")
	}
	f.R[3] = .9999e-12
	bad, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrCondition)
	if bad != nil {
		t.Fatal("condition limit")
	}
}

func TestRangeReplay(t *testing.T) {
	// A wide product or wide compensated partial sum cancels before mean publication.
	s := start(t, 0, []float64{1e308}, []float64{.125})
	f := scalarFrame(1, 0, false)
	f.F[0] = 2
	f.Shift[0] = -1e308
	r := step(t, s, f)
	cp := snapshot(t, posterior(t, r))
	bits(t, cp.Mean, []float64{1e308})
	near(t, cp.Covariance[0], .5)
	// FP underflows, but a different column of F rescales it into a finite
	// off-diagonal covariance. The independent exact quadratic form sees the term.
	// A scalar FP overflow cannot produce finite FPF with scalar positive P;
	// use mixed coordinates and a finite exact cancellation in the mean instead.
	s = start(t, 0, []float64{1e308, 1e308, -1e308}, diagonal(3, .125))
	g := denseFrame(1, 3, 1, 0)
	g.F = []float64{1, 1, 1, 0, 1, 0, 0, 0, 1}
	g.NoiseFactor = diagonal(3, 0)
	g.Shift = make([]float64, 3)
	r = step(t, s, g)
	cp = snapshot(t, posterior(t, r))
	bits(t, cp.Mean, []float64{1e308, 1e308, -1e308})
	// A product below min-subnormal rounds to zero individually; two such
	// products sum to the smallest subnormal at the mean publication boundary.
	tiny := math.SmallestNonzeroFloat64
	s = start(t, 0, []float64{tiny, tiny}, diagonal(2, 1))
	g = denseFrame(1, 2, 1, 0)
	g.F = []float64{.5, .5, 0, 1}
	g.Shift = make([]float64, 2)
	r = step(t, s, g)
	cp = snapshot(t, posterior(t, r))
	bits(t, cp.Mean, []float64{tiny, tiny})
	// A private FP product vanishes in the ordinary path, yet Q and the exact
	// cross term together create a representable covariance at the final boundary.
	s = start(t, 0, []float64{0, 0}, []float64{tiny, 0, 0, tiny})
	g = denseFrame(1, 2, 1, 0)
	g.F = []float64{.5, .5, 0, 1}
	g.NoiseFactor = diagonal(2, math.Ldexp(1, -537))
	g.Shift = make([]float64, 2)
	r = step(t, s, g)
	cp = snapshot(t, posterior(t, r))
	_, want := oraclePrediction([]float64{0, 0}, []float64{tiny, 0, 0, tiny}, g)
	bits(t, cp.Covariance, want)
	// Truly unrepresentable mean returns ErrNumeric, without changing old state.
	s = start(t, 0, []float64{math.MaxFloat64}, []float64{1})
	f = scalarFrame(1, 0, false)
	f.F[0] = 2
	f.Shift[0] = 0
	bad, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrNumeric)
	if bad != nil {
		t.Fatal("wide mean published")
	}
}

func TestInnovationRangeFailures(t *testing.T) {
	ctx := context.Background()
	for _, mode := range []string{"v", "U", "S"} {
		var s *kalman.State
		f := scalarFrame(1, 0, true)
		switch mode {
		case "v":
			s = start(t, 0, []float64{math.MaxFloat64}, []float64{1})
			f.H[0] = -1
			f.Z[0] = math.MaxFloat64
		case "U":
			s = start(t, 0, []float64{0}, []float64{math.MaxFloat64})
			f.H[0] = 2
		case "S":
			s = start(t, 0, []float64{0}, []float64{1})
			f.H[0] = 1e200
		}
		r, err := kalman.Step(ctx, s, f)
		mustErrorIs(t, err, kalman.ErrNumeric)
		mustErrorIs(t, err, kalman.ErrInnovation)
		if r != nil {
			t.Fatalf("partial %s", mode)
		}
	}
}

// TestMatrixRangeCause distinguishes a finite SPD input from a dependency
// condition estimate that cannot be represented in binary64.
func TestMatrixRangeCause(t *testing.T) {
	s, err := kalman.Start(context.Background(), kalman.Initial{Mean: []float64{0, 0}, Covariance: []float64{1, 0, 0, 1e-310}})
	mustErrorIs(t, err, kalman.ErrCovariance)
	mustErrorIs(t, err, kalman.ErrNumeric)
	mustErrorIs(t, err, matrix.ErrOverflow)
	if s != nil {
		t.Fatal("partial state")
	}
}

// TestInnovationRankLoss ensures that a positive full R is not sufficient when
// the rounded innovation covariance loses rank at its own publication boundary.
func TestInnovationRankLoss(t *testing.T) {
	s := start(t, 0, []float64{0}, []float64{1})
	f := scalarFrame(1, 0, true)
	f.H = []float64{1, 1}
	f.R = []float64{1e-20, 0, 0, 1e-20}
	f.Z = []float64{0, 0}
	f.Valid = []bool{true, true}
	r, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrInnovation)
	mustErrorIs(t, err, matrix.ErrNotPositiveDefinite)
	if r != nil {
		t.Fatal("singular innovation published")
	}
	sameState(t, s, start(t, 0, []float64{0}, []float64{1}))
}

// TestJosephSubnormalReplay independently checks exact covariance replay when
// the ordinary gain-noise term disappears, then checks a true loss of SPD.
func TestJosephSubnormalReplay(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	s := start(t, 0, []float64{0}, []float64{tiny})
	f := scalarFrame(1, 0, true)
	f.R[0] = 3 * tiny
	r := step(t, s, f)
	bits(t, snapshot(t, posterior(t, r)).Covariance, []float64{tiny})
	if !r.Updated {
		t.Fatal("zero residual still updates")
	}
	// Use a strictly smaller noise to make the exact posterior round to zero.
	// P=tiny, H=2, R=tiny gives P/(1+4)=tiny/5.
	f.H[0] = 2
	f.R[0] = tiny
	r, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrCovariance)
	mustErrorIs(t, err, matrix.ErrNotPositiveDefinite)
	if r != nil {
		t.Fatal("zero-rounded covariance published")
	}
}

// TestCorrectionRange rejects a representable innovation and gain whose
// required posterior mean is nevertheless too large to publish.
func TestCorrectionRange(t *testing.T) {
	s := start(t, 0, []float64{1e308}, []float64{100})
	f := scalarFrame(1, 1.5e308, true)
	f.H[0] = .5
	r, err := kalman.Step(context.Background(), s, f)
	mustErrorIs(t, err, kalman.ErrNumeric)
	if r != nil {
		t.Fatal("wide correction published")
	}
	bits(t, snapshot(t, s).Mean, []float64{1e308})
}

// TestConditionEstimateIdentity compares the adapter's diagnostic to the
// actual multi-RHS matrix solver rather than imposing an idealized condition.
func TestConditionEstimateIdentity(t *testing.T) {
	ctx := context.Background()
	s := start(t, 0, []float64{0}, []float64{1})
	f := denseFrame(1, 1, 2, 2)
	f.H = []float64{0, 0}
	for _, v := range []float64{1e-12, 1.0001e-12, .9999e-12} {
		f.R = []float64{1, 0, 0, v}
		a, err := matrix.NewDense(2, 2)
		if err != nil {
			t.Fatal(err)
		}
		rhs, err := matrix.NewDense(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 2; i++ {
			for j := 0; j < 2; j++ {
				if err = a.Set(i, j, f.R[i*2+j]); err != nil {
					t.Fatal(err)
				}
			}
		}
		factor, err := matrix.FactorCholesky(ctx, a, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		solved, err := factor.Solve(ctx, rhs)
		if err != nil {
			t.Fatal(err)
		}
		r, err := kalman.Step(ctx, s, f)
		if solved.ConditionEstimate > kalman.MaxCondition1 {
			mustErrorIs(t, err, kalman.ErrCondition)
			if r != nil {
				t.Fatal("partial result")
			}
		} else {
			if err != nil {
				t.Fatal(err)
			}
			bits(t, []float64{r.Condition1}, []float64{solved.ConditionEstimate})
		}
	}
}

// TestWideCompoundPrediction detects overflow of finite products inside FP,
// followed by representable cancellation in the complete quadratic form.
func TestWideCompoundPrediction(t *testing.T) {
	p := []float64{8e307, 7.9e307, 7.9e307, 8e307}
	s := start(t, 0, []float64{0, 0}, p)
	f := denseFrame(1, 2, 1, 0)
	f.F = []float64{4, -4, 0, .125}
	f.NoiseFactor = diagonal(2, 0)
	r := step(t, s, f)
	cp := snapshot(t, posterior(t, r))
	_, want := oraclePrediction([]float64{0, 0}, p, f)
	bits(t, cp.Covariance, want)
}

// TestSignedZeroSymmetry checks equality rather than bitwise input symmetry.
// Generated symmetric results, however, must mirror identical bit patterns.
func TestSignedZeroSymmetry(t *testing.T) {
	s := start(t, -1, []float64{0, 0}, []float64{1, math.Copysign(0, -1), 0, 1})
	f := denseFrame(0, 2, 2, 2)
	f.R = []float64{1, math.Copysign(0, -1), 0, 1}
	r := step(t, s, f)
	cp := snapshot(t, posterior(t, r))
	if math.Float64bits(cp.Covariance[1]) != math.Float64bits(cp.Covariance[2]) {
		t.Fatal("not mirrored")
	}
}

// TestCovarianceAndGainRange rejects required values outside binary64 even
// when all inputs and the mathematical model covariance are finite.
func TestCovarianceAndGainRange(t *testing.T) {
	ctx := context.Background()
	s := start(t, 0, []float64{0}, []float64{math.MaxFloat64})
	f := scalarFrame(1, 0, false)
	f.F[0] = 2
	r, err := kalman.Step(ctx, s, f)
	mustErrorIs(t, err, kalman.ErrNumeric)
	if r != nil {
		t.Fatal("wide prior published")
	}
	// U is finite but S is tiny, so the required gain cannot be represented.
	s = start(t, 0, []float64{0}, []float64{1e308})
	f = scalarFrame(1, 0, true)
	f.H[0] = 1e-316
	f.R[0] = math.SmallestNonzeroFloat64
	r, err = kalman.Step(ctx, s, f)
	mustErrorIs(t, err, kalman.ErrInnovation)
	mustErrorIs(t, err, kalman.ErrNumeric)
	mustErrorIs(t, err, matrix.ErrOverflow)
	if r != nil {
		t.Fatal("wide gain published")
	}
}
