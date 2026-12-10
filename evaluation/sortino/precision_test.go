// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test anchors exact range, cancellation residuals and normalization properties.
// The public facade is tested on independently constructed mathematical witnesses.
package sortino_test

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/sortino"
)

// TestSortino_ExactPowerOfTwoSweep checks every positive binary64 power of two.
// For [-1/2, 1/2, p, 0], n*B=1 and A=p, so the base ratio must equal p exactly.
// K=1/4 scales by one half; only the smallest subnormal rounds to zero.
func TestSortino_ExactPowerOfTwoSweep(t *testing.T) {
	const (
		minUnit     = -1074
		maxExponent = 1023
		quarter     = .25
	)
	for exponent := minUnit; exponent <= maxExponent; exponent++ {
		p := math.Ldexp(1, exponent)
		result := excess(t, []float64{-.5, .5, p, 0}, quarter)
		mustResult(t, result, sortino.Result{Value: p, Annualized: math.Ldexp(p, -1), Valid: true, AnnualizedValid: true, Count: 4})
	}
}

// TestSortino_WideCancellationResiduals protects contributions that would be lost in floating subtraction or summation.
// Opposite exact excesses of magnitude 2*MaxFloat64 cancel while smaller signed residuals remain meaningful.
func TestSortino_WideCancellationResiduals(t *testing.T) {
	m := math.MaxFloat64
	for _, residual := range []float64{1, -1, math.Ldexp(1, -500), -math.Ldexp(1, -500), math.SmallestNonzeroFloat64} {
		r := []float64{m, residual, -m, 0}
		target := []float64{-m, 0, m, 0}
		// Check both the unscaled subnormal regime and independent scaling with the largest K.
		for _, k := range []float64{0, m} {
			checkOracle(t, r, target, k)
			want := *evaluate(t, r, target, k)
			rng := rand.New(rand.NewSource(38101))
			for i := 0; i < 16; i++ {
				// Shuffle complete return/target pairs; never break temporal alignment.
				rng.Shuffle(len(r), func(a, b int) { r[a], r[b], target[a], target[b] = r[b], r[a], target[b], target[a] })
				mustResult(t, evaluate(t, r, target, k), want)
			}
		}
	}
	// The per-period score underflows, but annualization must preserve the residual.
	r := []float64{m, math.Ldexp(1, -500), -m, 0}
	target := []float64{-m, 0, m, 0}
	result := evaluate(t, r, target, m)
	mustBits(t, result.Value, 0, "base underflow")
	if !result.Valid || !result.AnnualizedValid || result.Annualized <= 0 {
		t.Fatalf("independent annualization lost a representable residual: %+v", result)
	}
}

// TestSortino_RepeatAndPaddingLaws distinguishes full-count normalization from a loss-only divisor.
// Repeating all matched observations preserves the ratio, but padding zero-excess observations changes n.
func TestSortino_RepeatAndPaddingLaws(t *testing.T) {
	r, target := fixture(37)
	want := *evaluate(t, r, target, 12)
	for _, repetitions := range []int{2, 5, 31} {
		// Repeating the same batch multiplies A, B and n by the same factor.
		rRepeated, tRepeated := slices.Repeat(r, repetitions), slices.Repeat(target, repetitions)
		w := want
		w.Count *= repetitions
		mustResult(t, evaluate(t, rRepeated, tRepeated, 12), w)
	}
	// A=1 and B=1; with n=4 the exact score is 1/2, regardless of the negative count of one.
	mustResult(t, excess(t, []float64{-1, 2, 0, 0}, 4), sortino.Result{Value: .5, Annualized: 1, Valid: true, AnnualizedValid: true, Count: 4})
	// Appending more equal-target observations keeps A and B unchanged but doubles sqrt(n).
	padded := make([]float64, 16)
	padded[0], padded[1] = -1, 2
	mustResult(t, excess(t, padded, 4), sortino.Result{Value: .25, Annualized: .5, Valid: true, AnnualizedValid: true, Count: 16})
}

// TestSortino_NegativeBoundAndTargetOnlyShortfalls verifies the lower bound without artificial clamping.
// All returns may be positive while targets create strictly negative exact excesses.
func TestSortino_NegativeBoundAndTargetOnlyShortfalls(t *testing.T) {
	r := []float64{.01, .02, .03, .04, .05}
	target := []float64{.02, .03, .04, .07, .08}
	checkOracle(t, r, target, 12)
	result := evaluate(t, r, target, 12)
	if !result.Valid || result.Value <= -1 || result.Value >= 0 {
		t.Fatalf("nonconstant negative excess must produce -1 < S < 0: %+v", result)
	}
	// Subnormal constant losses remain exactly -1 even across many cancellation polling blocks.
	values := make([]float64, 2049)
	for i := range values {
		values[i] = -math.SmallestNonzeroFloat64
	}
	mustResult(t, excess(t, values, 1), sortino.Result{Value: -1, Annualized: -1, Valid: true, AnnualizedValid: true, Count: len(values)})
}

// TestSortino_GridUnitSignTransition certifies midpoint rounding where the
// root lattice switches from a fractional quantum to an integer quantum.
// The four-pair construction has n*B=1, so its exact ratio is p+delta.
func TestSortino_GridUnitSignTransition(t *testing.T) {
	const firstIntegerGridExponent = 52 // Binary64 spacing becomes one at 2^52.
	for exponent := firstIntegerGridExponent - 1; exponent <= firstIntegerGridExponent+1; exponent++ {
		p := math.Ldexp(1, exponent)                  // Even lower significand at the binade origin.
		spacing := math.Nextafter(p, math.Inf(1)) - p // Exact local binary64 spacing.
		for _, tc := range []struct {
			name        string
			delta, want float64
		}{
			{"even midpoint", spacing / 2, p},
			{"odd midpoint", 3 * spacing / 2, p + 2*spacing},
			{"above midpoint", 3 * spacing / 4, p + spacing},
		} {
			// Keep the residual separate from p so the input does not pre-round the tie.
			r := []float64{-.5, .5, p, tc.delta}
			// K=1 preserves the exact ratio and exercises both requested outputs.
			got := excess(t, r, 1)
			mustBits(t, got.Value, tc.want, tc.name)
			mustResult(t, got, sortino.Result{Value: tc.want, Annualized: tc.want, Valid: true, AnnualizedValid: true, Count: len(r)})
			checkOracle(t, r, make([]float64, len(r)), 1)
		}
		// K=4 moves the unrounded root into the next binade. In particular,
		// exponent=51 crosses from a fractional base grid to an integer annual grid.
		r := []float64{-.5, .5, p, spacing / 2}
		mustResult(t, excess(t, r, 4), sortino.Result{Value: p, Annualized: 2 * p, Valid: true, AnnualizedValid: true, Count: len(r)})
		checkOracle(t, r, make([]float64, len(r)), 4)
	}
}
