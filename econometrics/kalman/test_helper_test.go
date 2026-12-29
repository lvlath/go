// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Independent helpers and rational conditional-moment oracle.
package kalman_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
)

const tolerance = 2e-14

// mustErrorIs checks the contractual sentinel rather than error text.
func mustErrorIs(t testing.TB, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v; want errors.Is(%v)", err, target)
	}
}

// start creates an admitted checkpoint and fails the owning test on error.
func start(t testing.TB, index int64, x, p []float64) *kalman.State {
	t.Helper()
	s, err := kalman.Start(context.Background(), kalman.Initial{Index: index, Mean: x, Covariance: p})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// step runs only the public canonical entry point.
func step(t testing.TB, s *kalman.State, f kalman.Frame) *kalman.Result {
	t.Helper()
	r, err := kalman.Step(context.Background(), s, f)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// snapshot consumes the immutable state through its detached public boundary.
func snapshot(t testing.TB, s *kalman.State) *kalman.Initial {
	t.Helper()
	v, err := s.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// posterior obtains the only continuation state after successful correction.
func posterior(t testing.TB, r *kalman.Result) *kalman.State {
	t.Helper()
	s, err := r.Posterior()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// prior returns the state before correction for independent oracle checks.
func prior(t testing.TB, r *kalman.Result) *kalman.State {
	t.Helper()
	s, err := r.Prior()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// near checks a relative-or-absolute error bound for moderate fixtures.
func near(t testing.TB, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > tolerance*math.Max(1, math.Abs(want)) {
		t.Fatalf("got %.17g want %.17g", got, want)
	}
}

// vector compares numeric fields in their documented storage order.
func vector(t testing.TB, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d want %d", len(got), len(want))
	}
	for i := range want {
		near(t, got[i], want[i])
	}
}

// bits compares floating values without losing signed-zero or subnormal identity.
func bits(t testing.TB, a, b []float64) {
	t.Helper()
	if (a == nil) != (b == nil) || len(a) != len(b) {
		t.Fatal("slice shape changed")
	}
	for i := range a {
		if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
			t.Fatalf("bit mismatch at %d: %g != %g", i, a[i], b[i])
		}
	}
}

// sameState checks the complete numeric continuation identity.
func sameState(t testing.TB, a, b *kalman.State) {
	t.Helper()
	x, y := snapshot(t, a), snapshot(t, b)
	if x.Index != y.Index {
		t.Fatal("index mismatch")
	}
	bits(t, x.Mean, y.Mean)
	bits(t, x.Covariance, y.Covariance)
}

// sameResult verifies diagnostics, both states and flags, not only the posterior.
func sameResult(t testing.TB, a, b *kalman.Result) {
	t.Helper()
	if a.Updated != b.Updated || math.Float64bits(a.Condition1) != math.Float64bits(b.Condition1) || (a.Observed == nil) != (b.Observed == nil) || len(a.Observed) != len(b.Observed) {
		t.Fatal("result metadata mismatch")
	}
	for i := range a.Observed {
		if a.Observed[i] != b.Observed[i] {
			t.Fatal("channel order mismatch")
		}
	}
	bits(t, a.Innovation, b.Innovation)
	bits(t, a.InnovationCovariance, b.InnovationCovariance)
	bits(t, a.Gain, b.Gain)
	sameState(t, prior(t, a), prior(t, b))
	sameState(t, posterior(t, a), posterior(t, b))
}

// scalarFrame fixes an identity transition and one sensor in physical units.
func scalarFrame(index int64, z float64, valid bool) kalman.Frame {
	return kalman.Frame{Index: index, F: []float64{1}, Shift: []float64{0}, NoiseFactor: []float64{0}, H: []float64{1}, R: []float64{1}, Z: []float64{z}, Valid: []bool{valid}}
}

// diagonal prepares row-major square input with known full rank when value>0.
func diagonal(n int, value float64) []float64 {
	a := make([]float64, n*n)
	for i := 0; i < n; i++ {
		a[i*n+i] = value
	}
	return a
}

// denseFrame creates deterministic nontrivial rectangular observation geometry.
func denseFrame(index int64, d, p, k int) kalman.Frame {
	f := kalman.Frame{Index: index, F: diagonal(d, 1), Shift: make([]float64, d), NoiseFactor: diagonal(d, .025), H: make([]float64, p*d), R: diagonal(p, 1), Z: make([]float64, p), Valid: make([]bool, p)}
	for i := 0; i < p; i++ {
		f.Z[i] = float64(i+1) / 8
		f.Valid[i] = i < k
		for j := 0; j < d; j++ {
			f.H[i*d+j] = float64((i+j)%5-2) / 16
		}
	}
	return f
}

// q maps one finite binary64 value onto its exact rational lattice point.
func q(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }

// addProduct accumulates an exact rational product without mutating operands.
func addProduct(dst, a, b *big.Rat) { dst.Add(dst, new(big.Rat).Mul(a, b)) }

// oracleCondition eliminates the observed block of the joint Gaussian matrix
// [S U^T v; U P x]. The bottom-right Schur complement is the conditional
// covariance and the last column is handled with a negative innovation so the
// elimination returns x+U*S^-1*v. No Joseph or Cholesky arithmetic is used.
// Inputs are the already published prior, a frame, and the original mask.
func oracleCondition(t testing.TB, base *kalman.Initial, f kalman.Frame) ([]float64, []float64) {
	t.Helper()
	d, p := len(base.Mean), len(f.Z)
	var ids []int
	for i, v := range f.Valid {
		if v {
			ids = append(ids, i)
		}
	}
	k := len(ids)
	n := k + d
	a := make([][]*big.Rat, n)
	for i := range a {
		a[i] = make([]*big.Rat, n+1)
		for j := range a[i] {
			a[i][j] = new(big.Rat)
		}
	}
	// Build cross-covariance and innovation covariance directly from P and H.
	for i, oi := range ids {
		a[i][n].Neg(q(f.Z[oi]))
		for j := 0; j < d; j++ {
			addProduct(a[i][n], q(f.H[oi*d+j]), q(base.Mean[j]))
		}
		for j := 0; j < d; j++ {
			for u := 0; u < d; u++ {
				addProduct(a[i][k+j], q(f.H[oi*d+u]), q(base.Covariance[u*d+j]))
			}
			a[k+j][i].Set(a[i][k+j])
		}
		for j, oj := range ids {
			a[i][j].SetFloat64(f.R[oi*p+oj])
			for u := 0; u < d; u++ {
				for v := 0; v < d; v++ {
					m := new(big.Rat).Mul(q(f.H[oi*d+u]), q(base.Covariance[u*d+v]))
					addProduct(a[i][j], m, q(f.H[oj*d+v]))
				}
			}
		}
	}
	for i := 0; i < d; i++ {
		a[k+i][n].SetFloat64(base.Mean[i])
		for j := 0; j < d; j++ {
			a[k+i][k+j].SetFloat64(base.Covariance[i*d+j])
		}
	}
	// SPD S guarantees nonzero leading pivots; eliminate only observation rows.
	for pivot := 0; pivot < k; pivot++ {
		if a[pivot][pivot].Sign() == 0 {
			t.Fatal("zero oracle pivot")
		}
		for row := pivot + 1; row < n; row++ {
			m := new(big.Rat).Quo(a[row][pivot], a[pivot][pivot])
			for col := pivot + 1; col <= n; col++ {
				a[row][col].Sub(a[row][col], new(big.Rat).Mul(m, a[pivot][col]))
			}
			a[row][pivot].SetInt64(0)
		}
	}
	x, c := make([]float64, d), make([]float64, d*d)
	for i := 0; i < d; i++ {
		x[i], _ = a[k+i][n].Float64()
		for j := 0; j < d; j++ {
			c[i*d+j], _ = a[k+i][k+j].Float64()
		}
	}
	return x, c
}

// oraclePrediction computes the prior without compensated floating products.
// It directly expands the full quadratic form for small independent fixtures.
func oraclePrediction(x, p []float64, f kalman.Frame) ([]float64, []float64) {
	d := len(x)
	mean, cov := make([]float64, d), make([]float64, d*d)
	for i := 0; i < d; i++ {
		m := q(f.Shift[i])
		for j := 0; j < d; j++ {
			addProduct(m, q(f.F[i*d+j]), q(x[j]))
		}
		mean[i], _ = m.Float64()
		for j := 0; j < d; j++ {
			s := new(big.Rat)
			for u := 0; u < d; u++ {
				addProduct(s, q(f.NoiseFactor[i*d+u]), q(f.NoiseFactor[j*d+u]))
				for v := 0; v < d; v++ {
					a := new(big.Rat).Mul(q(f.F[i*d+u]), q(p[u*d+v]))
					addProduct(s, a, q(f.F[j*d+v]))
				}
			}
			cov[i*d+j], _ = s.Float64()
		}
	}
	return mean, cov
}
