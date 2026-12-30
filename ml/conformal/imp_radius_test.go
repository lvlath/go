// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal_test verifies rank, calibration score and admission laws.
// All calls use the exported package surface; no private state is fabricated.
package conformal_test

import (
	"context"
	"math"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/ml/conformal"
)

// TestTinyCalibration anchors all three attainable/unavailable ranks and the smallest sample.
func TestTinyCalibration(t *testing.T) {
	rows := points(0, -2, 0, 1, -1)
	for _, tc := range []struct {
		name            string
		p               conformal.Plan
		k, below, equal int
		radius          float64
		finite          bool
	}{
		{"three-with-ties", plan(2, 5, 4), 3, 1, 2, 1, true},
		{"maximum", plan(1, 5, 4), 4, 3, 1, 2, true},
		{"unavailable", plan(1, 10, 4), 5, 4, 0, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := mustFit(t, rows, tc.p)
			mustOracle(t, rows, tc.p, r)
			mustEqualInt(t, r.Rank, tc.k, "rank")
			mustEqualInt(t, r.Below, tc.below, "below")
			mustEqualInt(t, r.Equal, tc.equal, "equal")
			mustFloat(t, r.Radius, tc.radius, "radius")
			mustEqualBool(t, r.Finite, tc.finite, "finite")
			out := mustApply(t, r.Model, []conformal.Bounds{point(3)})
			b, ok := out.At(0)
			mustEqualBool(t, ok, tc.finite, "At availability")
			if ok {
				mustBounds(t, b, conformal.Bounds{Lower: 3 - tc.radius, Upper: 3 + tc.radius})
			} else if out.Intervals != nil || b != (conformal.Bounds{}) || out.Count != 1 {
				t.Fatal("unavailable result is not explicit")
			}
		})
	}
	for _, p := range []conformal.Plan{plan(1, 2, 1), plan(1, 3, 1), plan(2, 3, 1)} {
		one := points(7, 5)
		mustOracle(t, one, p, mustFit(t, one, p))
	}
}

// TestUnreducedAlpha proves equivalent fractions preserve numerical diagnostics and intervals.
func TestUnreducedAlpha(t *testing.T) {
	rows := points(0, -2, 0, 1, -1)
	a := mustFit(t, rows, plan(2, 5, 4))
	b := mustFit(t, rows, plan(4, 10, 4))
	if a.Rank != b.Rank || a.Radius != b.Radius || a.Below != b.Below || a.Equal != b.Equal || a.Finite != b.Finite {
		t.Fatal("unreduced fraction changed calibration")
	}
	preds := []conformal.Bounds{point(-3), {Lower: 1, Upper: 9}}
	if !slices.Equal(mustApply(t, a.Model, preds).Intervals, mustApply(t, b.Model, preds).Intervals) {
		t.Fatal("equivalent fractions changed application")
	}
}

// TestRankNearLimit uses a genuine no-allocation acquisition preflight, not a test export.
// The counterexample is exactly one rank above the float64 approximation.
func TestRankNearLimit(t *testing.T) {
	const n = conformal.MaxRowsLimit
	for _, count := range []int{1, 7, n - 1, n} {
		for _, a := range []conformal.Fraction{{Num: 1, Den: 2}, {Num: 1, Den: math.MaxUint32}, {Num: 2, Den: math.MaxUint32}, {Num: math.MaxUint32 - 1, Den: math.MaxUint32}, {Num: 4, Den: 10}, {Num: 1, Den: 1 << 31}} {
			p := conformal.Plan{Alpha: a, MaxRows: n}
			k, err := p.Rank(count)
			if err != nil {
				t.Fatal(err)
			}
			mustEqualInt(t, k, exactRank(count, a), "exact preflight")
		}
	}
	p := plan(2, math.MaxUint32, n)
	k, err := p.Rank(n)
	if err != nil {
		t.Fatal(err)
	}
	mustEqualInt(t, k, n+1, "float64 counterexample")

	// The adjacent denominators straddle the exact finite-rank threshold at n+1.
	// Both the integral quotient and the rounded-up maximum rank must survive narrowing.
	for _, tc := range []struct {
		name string
		a    conformal.Fraction
		want int
	}{
		{"exact threshold", conformal.Fraction{Num: 1, Den: math.MaxInt32}, n},
		{"just unavailable", conformal.Fraction{Num: 1, Den: math.MaxInt32 + 1}, n + 1},
		{"unreduced threshold", conformal.Fraction{Num: 2, Den: 2 * math.MaxInt32}, n},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Use the public preflight; the sample size need not be allocated.
			got, err := (conformal.Plan{Alpha: tc.a, MaxRows: n}).Rank(n)
			if err != nil {
				t.Fatal(err)
			}
			// Verify both the explicit boundary witness and the independent rational oracle.
			mustEqualInt(t, got, tc.want, "conversion boundary")
			mustEqualInt(t, got, exactRank(n, tc.a), "exact boundary oracle")
		})
	}
	// No huge slice is required to test the integer boundary on 32-bit targets either.
	if allocations := testing.AllocsPerRun(100, func() { _, _ = p.Rank(n) }); allocations != 0 {
		t.Fatalf("preflight allocates: %g", allocations)
	}
}

// TestRankAdmission exercises the public preflight's error priority and exact zero on failure.
func TestRankAdmission(t *testing.T) {
	for _, tc := range []struct {
		p    conformal.Plan
		n    int
		want error
	}{
		{conformal.Plan{}, 0, conformal.ErrPlan},
		{plan(1, 2, 2), -1, conformal.ErrPlan},
		{plan(1, 2, 2), 0, conformal.ErrEmpty},
		{plan(1, 2, 2), 3, conformal.ErrBudget},
	} {
		k, err := tc.p.Rank(tc.n)
		mustErrorIs(t, err, tc.want)
		mustEqualInt(t, k, 0, "failed rank")
	}
}

// TestLeaveOneOutCoverage exhaustively removes each held-out row for n<=8.
// Distinct integral scores attain exactly k covers; ties must not reduce that count.
func TestLeaveOneOutCoverage(t *testing.T) {
	for n := 1; n <= 8; n++ {
		for den := uint32(2); den <= 10; den++ {
			for num := uint32(1); num < den; num++ {
				p := plan(num, den, n+1)
				k := exactRank(n, p.Alpha)
				for _, ties := range []bool{false, true} {
					covered := 0
					for held := 0; held <= n; held++ {
						rows := make([]conformal.Example, 0, n)
						value := func(i int) float64 {
							if ties {
								return float64(i/2 + 1)
							}
							return float64(i + 1)
						}
						for i := 0; i <= n; i++ {
							if i != held {
								rows = append(rows, conformal.Example{Base: point(0), Target: value(i)})
							}
						}
						r := mustFit(t, rows, p)
						mustOracle(t, rows, p, r)
						b, ok := mustApply(t, r.Model, []conformal.Bounds{point(0)}).At(0)
						if k == n+1 {
							if ok {
								t.Fatal("unavailable rank became finite")
							}
							continue
						}
						if !ok {
							t.Fatal("attainable rank unavailable")
						}
						y := value(held)
						if b.Lower <= y && y <= b.Upper {
							covered++
						}
					}
					if k <= n && ((!ties && covered != k) || (ties && covered < k)) {
						t.Fatalf("n=%d alpha=%d/%d ties=%t coverage=%d want rank=%d", n, num, den, ties, covered, k)
					}
				}
			}
		}
	}
}

// TestRationalOrderStatistic exercises mixed signed, wide and repeated scores on bounded fixtures.
func TestRationalOrderStatistic(t *testing.T) {
	rng := rand.New(rand.NewSource(53017))
	for trial := 0; trial < 180; trial++ {
		n := 1 + rng.Intn(18)
		rows := make([]conformal.Example, n)
		for i := range rows {
			l := math.Ldexp(float64(rng.Intn(33)-16), rng.Intn(80)-40)
			u := l + math.Ldexp(float64(rng.Intn(8)), rng.Intn(80)-40)
			y := math.Ldexp(float64(rng.Intn(33)-16), rng.Intn(80)-40)
			rows[i] = conformal.Example{Base: conformal.Bounds{Lower: l, Upper: u}, Target: y}
		}
		den := uint32(2 + rng.Intn(30))
		p := plan(1+uint32(rng.Intn(int(den)-1)), den, n)
		before := slices.Clone(rows)
		mustOracle(t, rows, p, mustFit(t, rows, p))
		if !slices.Equal(before, rows) {
			t.Fatal("Fit changed input order or values")
		}
	}
	// Distinct exact scores can share one upward-rounded representable radius.
	rows := []conformal.Example{{Base: point(1), Target: -math.Ldexp(1, -54)}, {Base: point(1), Target: -math.Ldexp(1, -55)}, {Base: point(0), Target: 1}}
	p := plan(1, 2, 3)
	r := mustFit(t, rows, p)
	mustOracle(t, rows, p, r)
	mustEqualInt(t, r.Equal, 2, "rounded tie")
}

// TestMissingClassIrrelevant proves regression calibration does not require class labels or both signs.
func TestMissingClassIrrelevant(t *testing.T) {
	for _, rows := range [][]conformal.Example{points(0, 1, 2, 3, 4), points(0, -1, -2, -3, -4), points(0, 0, 0, 0, 0)} {
		p := plan(1, 5, 4)
		mustOracle(t, rows, p, mustFit(t, rows, p))
	}
}

// TestFitValidationPrecedence checks every admission class and late data errors before arithmetic.
func TestFitValidationPrecedence(t *testing.T) {
	ctx := context.Background()
	p := plan(1, 2, 4)
	bad := []conformal.Example{{Base: conformal.Bounds{Lower: 2, Upper: 1}, Target: math.NaN()}}
	mustFitError(nil, t, bad, conformal.Plan{}, conformal.ErrNilContext, -1)
	c, cancel := context.WithCancel(ctx)
	cancel()
	mustFitError(c, t, bad, conformal.Plan{}, context.Canceled, -1)
	deadline, release := context.WithDeadline(ctx, time.Time{})
	defer release()
	mustFitError(deadline, t, nil, conformal.Plan{}, context.DeadlineExceeded, -1)
	for _, invalid := range []conformal.Plan{{}, plan(0, 5, 4), plan(1, 0, 4), plan(2, 2, 4), plan(3, 2, 4), plan(1, 2, 0), plan(1, 2, -1), plan(1, 2, conformal.MaxRowsLimit+1)} {
		mustFitError(ctx, t, nil, invalid, conformal.ErrPlan, -1)
	}
	mustFitError(ctx, t, nil, p, conformal.ErrEmpty, -1)
	mustFitError(ctx, t, append(bad, bad...), plan(1, 2, 1), conformal.ErrBudget, -1)
	mustFitError(ctx, t, bad, p, conformal.ErrBounds, 0)
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		mustFitError(ctx, t, []conformal.Example{{Base: conformal.Bounds{Lower: v, Upper: 0}}}, p, conformal.ErrBounds, 0)
		mustFitError(ctx, t, []conformal.Example{{Base: conformal.Bounds{Lower: 0, Upper: v}}}, p, conformal.ErrBounds, 0)
		mustFitError(ctx, t, points(0, v), p, conformal.ErrValue, 0)
	}
	rows := []conformal.Example{{Base: point(math.MaxFloat64), Target: -math.MaxFloat64}, {Base: point(0), Target: math.NaN()}}
	mustFitError(ctx, t, rows, p, conformal.ErrValue, 1)
	rows[1] = bad[0]
	mustFitError(ctx, t, rows, p, conformal.ErrBounds, 1)
	rows[1] = conformal.Example{}
	mustFitError(ctx, t, rows, p, conformal.ErrNumeric, 0)
	mustFitError(ctx, t, rows, plan(1, 100, 4), conformal.ErrNumeric, 0)
	// First malformed row wins over a different later class.
	mustFitError(ctx, t, []conformal.Example{{Target: math.NaN()}, bad[0]}, p, conformal.ErrValue, 0)
}

// TestFitCancellation checks every observed phase checkpoint and all stride positions.
// A successful pass over 513 rows includes three checkpoints per row pass (0,256,512).
func TestFitCancellation(t *testing.T) {
	rows := points(0, make([]float64, 513)...)
	for _, p := range []conformal.Plan{plan(1, 2, 513), plan(1, 1000, 513)} {
		probe := newStepContext(0)
		r, err := conformal.Fit(probe, rows, p)
		probe.cancel()
		if err != nil {
			t.Fatal(err)
		}
		want := 15
		if !r.Finite {
			want = 12
		}
		mustEqualInt(t, probe.calls, want, "Fit checkpoint schedule")
		for stop := 1; stop <= probe.calls; stop++ {
			c := newStepContext(stop)
			mustFitError(c, t, rows, p, context.Canceled, -1)
			c.cancel()
		}
	}
}

// FuzzCalibrationScore exercises arbitrary finite bounds and targets, plus malformed rows.
// Exact rational arithmetic determines the nonnegative score and independently classifies the
// prescribed intermediate domain, so unnecessary opposite-side overflow cannot pass unnoticed.
func FuzzCalibrationScore(f *testing.F) {
	for _, seed := range [][3]uint64{
		{0, 0, 0}, {0, 0, 1},
		{math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), math.Float64bits(math.MaxFloat64)},
		{math.Float64bits(1), math.Float64bits(1), math.Float64bits(-math.Ldexp(1, -54))},
		{math.Float64bits(-3 * math.Ldexp(1, 970)), math.Float64bits(-3 * math.Ldexp(1, 970)), math.Float64bits(-math.MaxFloat64)},
		{0, 0, 0x7ff8000000000001},
	} {
		f.Add(seed[0], seed[1], seed[2])
	}
	f.Fuzz(func(t *testing.T, lbits, ubits, ybits uint64) {
		l, u, y := math.Float64frombits(lbits), math.Float64frombits(ubits), math.Float64frombits(ybits)
		row := conformal.Example{Base: conformal.Bounds{Lower: l, Upper: u}, Target: y}
		p := plan(1, 2, 1)
		rows := []conformal.Example{row}
		ctx := context.Background()
		if math.IsInf(l, 0) || math.IsInf(u, 0) || math.IsNaN(l) || math.IsNaN(u) || l > u {
			mustFitError(ctx, t, rows, p, conformal.ErrBounds, 0)
			return
		}
		if math.IsInf(y, 0) || math.IsNaN(y) {
			mustFitError(ctx, t, rows, p, conformal.ErrValue, 0)
			return
		}
		// Determine the required side through exact comparison of the original operands.
		admitted := true
		if rat(y).Cmp(rat(l)) < 0 {
			admitted = admitsOuter(l, -y, true)
		}
		if rat(y).Cmp(rat(u)) > 0 {
			admitted = admitsOuter(y, -u, true)
		}
		if !admitted {
			mustFitError(ctx, t, rows, p, conformal.ErrNumeric, 0)
			return
		}
		r := mustFit(t, rows, p)
		mustOracle(t, rows, p, r)
		mustMinimalOuter(t, r.Radius, exactScore(row), true)
	})
}

// TestRankFullUnsignedDomain compares the checked rank boundary with the independent
// big.Int complement formula. Random cases span the full uint32 denominator domain;
// no example slice is constructed, even for a count near the signed 32-bit limit.
func TestRankFullUnsignedDomain(t *testing.T) {
	const trials = 4096
	rng := rand.New(rand.NewSource(53018))
	for i := 0; i < trials; i++ {
		// Map arbitrary unsigned bits to an admissible fraction without float conversion.
		den := rng.Uint32()
		if den < 2 {
			den = 2
		}
		num := 1 + rng.Uint32()%(den-1)
		n := 1 + rng.Intn(conformal.MaxRowsLimit)
		p := plan(num, den, conformal.MaxRowsLimit)
		got, err := p.Rank(n)
		if err != nil {
			t.Fatal(err)
		}
		mustEqualInt(t, got, exactRank(n, p.Alpha), "wide exact rank")
		// Independently check the finite-rank predicate using the complementary count.
		wantFinite := (uint64(n)+1)*uint64(num) >= uint64(den)
		mustEqualBool(t, got <= n, wantFinite, "finite rank threshold")
	}
}

// TestRankSignedAdmission exercises both native-int extremes before any narrowing.
// A negative proposed count is a plan error; a positive over-limit count is a budget error.
func TestRankSignedAdmission(t *testing.T) {
	p := plan(1, 2, conformal.MaxRowsLimit)
	for _, tc := range []struct {
		count int
		want  error
	}{
		{math.MinInt, conformal.ErrPlan},
		{math.MaxInt, conformal.ErrBudget},
	} {
		rank, err := p.Rank(tc.count)
		mustErrorIs(t, err, tc.want)
		mustEqualInt(t, rank, 0, "invalid signed count")
	}
}

// TestRankFitParity verifies that no public preflight or kernel computes a different rank.
// The small fitted samples exercise both finite and unavailable models with many exact fractions.
func TestRankFitParity(t *testing.T) {
	for n := 1; n <= 32; n++ {
		rows := points(0, make([]float64, n)...)
		for den := uint32(2); den <= 12; den++ {
			for num := uint32(1); num < den; num++ {
				p := plan(num, den, n)
				k, err := p.Rank(n)
				if err != nil {
					t.Fatal(err)
				}
				f := mustFit(t, rows, p)
				mustEqualInt(t, f.Rank, k, "Fit and preflight rank")
				mustEqualBool(t, f.Finite, k <= n, "Fit and preflight availability")
				r := mustApply(t, f.Model, []conformal.Bounds{point(1)})
				mustEqualBool(t, r.Finite, f.Finite, "model rank availability")
			}
		}
	}
}
