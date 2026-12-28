// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic_test contains independent public-contract witnesses.
// The dense reference is intentionally limited to small, well-conditioned tests, never production.
package logistic_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/ml/logistic"
)

// mustErrorIs checks error identity rather than formatting or wrapping depth.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v; want errors.Is(..., %v)", err, target)
	}
}

// isNilLike recognizes only the explicit nilability contract, not arbitrary Go values.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if v, ok := value.(interface{ IsNil() bool }); ok {
		return v.IsNil()
	}
	return false
}

// mustNilState anchors typed-nil and non-nil zero-value distinctions.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool checks a named boolean invariant.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t; want %t", op, got, want)
	}
}

// mustEqualInt checks an exact count or dimension.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d; want %d", op, got, want)
	}
}

// mustEqualString checks stable caller-side scenario labels, never sentinel messages.
func mustEqualString(t *testing.T, got, want string, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q; want %q", op, got, want)
	}
}

// mustClose checks finite approximate equality with an explicit absolute tolerance.
func mustClose(t *testing.T, got, want, tol float64, op string) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > tol {
		t.Fatalf("%s: got %.17g; want %.17g (abs tol %.3g)", op, got, want, tol)
	}
}

// mustFit obtains a successful model and verifies the public convergence/counter contract.
func mustFit(t *testing.T, d logistic.Data, p logistic.Plan) *logistic.FitResult {
	t.Helper()
	r, err := logistic.Fit(context.Background(), d, p)
	if err != nil || r == nil || r.Model == nil {
		t.Fatalf("Fit: result=%v error=%v", r, err)
	}
	if math.IsNaN(r.Objective) || math.IsInf(r.Objective, 0) || r.Objective < 0 || math.IsNaN(r.GradientInf) || r.GradientInf < 0 || r.GradientInf > 1e-8 || r.Evaluations < 1 || r.Evaluations > 2001 || r.Iterations < 0 || r.Iterations > 200 || r.Iterations >= r.Evaluations {
		t.Fatalf("Fit diagnostics: %+v", r)
	}
	return r
}

// mustWeights retrieves a detached intercept-first vector from the real API.
func mustWeights(t *testing.T, m *logistic.Model) []float64 {
	t.Helper()
	w, err := m.Coefficients()
	if err != nil {
		t.Fatal(err)
	}
	return w
}

// mustPredict retrieves the full logit/probability artifact, preserving endpoint diagnostics.
func mustPredict(t *testing.T, m *logistic.Model, x []float64) logistic.PredictionResult {
	t.Helper()
	p, err := m.Predict(context.Background(), x)
	if err != nil || p == nil {
		t.Fatalf("Predict: %v %v", p, err)
	}
	return *p
}

// separatedRoot independently bisects w=1/(1+exp(w)) on its analytical bracket.
func separatedRoot() float64 {
	lo, hi := 0.0, 1.0
	for hi-lo > 1e-13 {
		mid := (lo + hi) / 2
		if mid < 1/(1+math.Exp(mid)) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// referenceLoss evaluates the Bernoulli loss from the signed margin using an independent identity.
// The wide branch uses log1p and avoids overflow of exp at large wrong-class margins.
func referenceLoss(z float64, y uint8) float64 {
	t := (1 - 2*float64(y)) * z
	if t > 0 {
		return t + math.Log1p(math.Exp(-t))
	}
	return math.Log1p(math.Exp(t))
}

// referenceResidual uses the signed-margin derivative, including the tiny positive-label tail.
// It never obtains the negative residual by subtracting one from a rounded probability.
func referenceResidual(z float64, y uint8) float64 {
	s := 1 - 2*float64(y)
	t := s * z
	if t >= 0 {
		return s / (1 + math.Exp(-t))
	}
	return s * math.Exp(t) / (1 + math.Exp(t))
}

// referenceEvaluate computes the unscaled sum objective n*J and its full gradient/Hessian.
// The dense independent Newton reference operates only on moderate small fixtures, not extreme-range arithmetic.
// Stage 1: augment a local row with its implicit one. Stage 2: accumulate outer products and gradient.
// Stage 3: attach two half-weighted prior observations and n*lambda slope regularization.
func referenceEvaluate(d logistic.Data, p logistic.Plan, w []float64) (float64, []float64, []float64) {
	q := len(w)
	g, h := make([]float64, q), make([]float64, q*q)
	row := make([]float64, q)
	row[0] = 1
	f := 0.0
	for i, y := range d.Y {
		copy(row[1:], d.X[i*d.Cols:(i+1)*d.Cols])
		z := 0.0
		for j, x := range row {
			z += w[j] * x
		}
		f += referenceLoss(z, y)
		e := referenceResidual(z, y)
		// Product of both complementary probabilities, stable on either sign.
		curvature := -referenceResidual(z, 0) * referenceResidual(z, 1)
		for j, x := range row {
			g[j] += e * x
			for k, v := range row {
				h[j*q+k] += curvature * x * v
			}
		}
	}
	// Two equal pseudo-observations at zero features, with opposite labels.
	a := p.BalancedPriorMass / 2
	f += a * (referenceLoss(w[0], 0) + referenceLoss(w[0], 1))
	g[0] += a * (referenceResidual(w[0], 0) + referenceResidual(w[0], 1))
	h[0] += -p.BalancedPriorMass * referenceResidual(w[0], 0) * referenceResidual(w[0], 1)
	lambda := float64(d.Rows) * p.L2
	for j := 1; j < q; j++ {
		f += lambda * w[j] * w[j] / 2
		g[j] += lambda * w[j]
		h[j*q+j] += lambda
	}
	return f, g, h
}

// normInf returns the maximum absolute coordinate in the independent oracle.
func normInf(x []float64) float64 {
	v := 0.0
	for _, a := range x {
		v = math.Max(v, math.Abs(a))
	}
	return v
}

// solveDense solves a small linear system by partial-pivot Gaussian elimination.
// Both arrays are owned by the oracle and may be mutated. Singular pivots fail explicitly.
func solveDense(t *testing.T, a, b []float64) []float64 {
	t.Helper()
	n := len(b)
	for j := 0; j < n; j++ {
		pivot := j
		for i := j + 1; i < n; i++ {
			if math.Abs(a[i*n+j]) > math.Abs(a[pivot*n+j]) {
				pivot = i
			}
		}
		if math.Abs(a[pivot*n+j]) < 1e-14 {
			t.Fatalf("reference singular pivot %d", j)
		}
		for k := j; k < n; k++ {
			a[j*n+k], a[pivot*n+k] = a[pivot*n+k], a[j*n+k]
		}
		b[j], b[pivot] = b[pivot], b[j]
		for i := j + 1; i < n; i++ {
			factor := a[i*n+j] / a[j*n+j]
			for k := j + 1; k < n; k++ {
				a[i*n+k] -= factor * a[j*n+k]
			}
			b[i] -= factor * b[j]
		}
	}
	for i := n - 1; i >= 0; i-- {
		for j := i + 1; j < n; j++ {
			b[i] -= a[i*n+j] * b[j]
		}
		b[i] /= a[i*n+i]
	}
	return b
}

// referenceNewton independently minimizes n*J with a dense exact-gradient Newton iteration.
// It starts from zero, uses gradient-reducing backtracking, and rejects nonconvergence.
// Complexity: O(iterations*(n*d*d+d*d*d)) on small fixtures only.
func referenceNewton(t *testing.T, d logistic.Data, p logistic.Plan) []float64 {
	t.Helper()
	w := make([]float64, d.Cols+1)
	for iteration := 0; iteration < 100; iteration++ {
		_, g, h := referenceEvaluate(d, p, w)
		norm := normInf(g)
		if norm < 1e-13 {
			return w
		}
		step := solveDense(t, h, g)
		accepted := false
		for factor := 1.0; factor >= 0x1p-20; factor /= 2 {
			candidate := make([]float64, len(w))
			for j := range w {
				candidate[j] = w[j] - factor*step[j]
			}
			_, next, _ := referenceEvaluate(d, p, candidate)
			if normInf(next) < norm {
				w, accepted = candidate, true
				break
			}
		}
		if !accepted {
			t.Fatal("independent Newton could not reduce gradient")
		}
	}
	t.Fatal("independent Newton did not converge")
	return nil
}

// referenceLogit uses exact rational binary64 products as an independent predictor witness.
func referenceLogit(w, row []float64) float64 {
	var sum, a, b, term big.Rat
	sum.SetFloat64(w[0])
	for j, x := range row {
		a.SetFloat64(w[j+1])
		b.SetFloat64(x)
		term.Mul(&a, &b)
		sum.Add(&sum, &term)
	}
	v, _ := sum.Float64()
	return v
}

// pollContext deterministically cancels on a selected Err call, using a real cancelable context.
// It is confined to one synchronous Fit or Predict call and does not simulate wall-clock timing.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

// newPollContext initializes a private cancellation counter; a zero limit records all checks.
func newPollContext(at int) *pollContext {
	ctx, cancel := context.WithCancel(context.Background())
	return &pollContext{Context: ctx, cancel: cancel, at: at}
}

// Err counts logical cancellation gates and makes cancellation permanent at the selected gate.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// oracleFixture builds twelve fixed, moderate design regimes with varied dimensions and class balance.
// The final two represent rare all-negative/all-positive windows with explicit prior anchoring.
func oracleFixture(index int) (logistic.Data, logistic.Plan) {
	n, d := 16+index, 1+index%4
	data := logistic.Data{Rows: n, Cols: d, X: make([]float64, n*d), Y: make([]uint8, n)}
	for i := range data.Y {
		for j := 0; j < d; j++ {
			data.X[i*d+j] = 0.8*math.Sin(float64((i+1)*(j+2)+index)) + 0.15*float64(j)
		}
		if (i*7+index*3)%11 < 2+index%7 {
			data.Y[i] = 1
		}
		if index == 10 {
			data.Y[i] = 0
		}
		if index == 11 {
			data.Y[i] = 1
		}
	}
	p := logistic.Plan{L2: 0.05 + float64(index%3)*0.25, BalancedPriorMass: float64(index % 4)}
	if index >= 10 {
		p.BalancedPriorMass = 1
	}
	return data, p
}

// legacyFeature applies the explicit legacy caller-side transform to one finite feature.
// It is not a library default: training scales at or below 1e-12 force a zero,
// even for novel inference values; other columns use population scale and clip to [-5,5].
func legacyFeature(x, center, scale float64) float64 {
	const minimumScale = 1e-12
	const clipLimit = 5.0
	if scale <= minimumScale {
		return 0
	}
	return math.Max(-clipLimit, math.Min(clipLimit, (x-center)/scale))
}

// benchmarkData creates finite deterministic design rows with mixed labels and correlated features.
// It keeps the requested shape exactly, so reported workload and memory remain comparable.
func benchmarkData(rows, cols int) logistic.Data {
	d := logistic.Data{Rows: rows, Cols: cols, X: make([]float64, rows*cols), Y: make([]uint8, rows)}
	for i := range d.Y {
		if i%3 == 0 {
			d.Y[i] = 1
		}
		for j := 0; j < cols; j++ {
			d.X[i*cols+j] = math.Sin(float64((i + 1) * (j + 1)))
		}
	}
	return d
}
