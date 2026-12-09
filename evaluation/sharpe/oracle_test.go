// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test exercises independent exact-rational numerical evidence.
// The oracle lives in test_helper_test.go and never calls the production kernel.
package sharpe_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/evaluation/sharpe"
)

// TestSharpe_RoundingCells protects ties, carries, subnormal spacing and strict finite range.
func TestSharpe_RoundingCells(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	m := math.MaxFloat64
	half := math.Ldexp(1, -53)
	for _, tc := range []struct {
		name  string
		r, rf []float64
		want  float64
	}{
		{"even normal lower", []float64{0, 2}, []float64{-half, -half}, 1},
		{"odd normal lower", []float64{0, 2}, []float64{-3 * half, -3 * half}, math.Nextafter(math.Nextafter(1, 2), 2)},
		{"binade carry", []float64{1, 3}, []float64{half, half}, 2},
		{"even subnormal zero", []float64{2, -2}, []float64{-s, -s}, 0},
		{"odd subnormal lower", []float64{2, -2}, []float64{-3 * s, -3 * s}, 2 * s},
		{"negative zero canonical", []float64{2, -2}, []float64{s, s}, 0},
		{"negative normal", []float64{0, -2}, []float64{3 * half, 3 * half}, -math.Nextafter(math.Nextafter(1, 2), 2)},
		{"normal boundary carry", []float64{2, -2}, []float64{-(math.Ldexp(1, -1021) - s), -(math.Ldexp(1, -1021) - s)}, math.Ldexp(1, -1022)},
		{"exact max", []float64{m, m}, []float64{1, -1}, m},
		{"exact negative max", []float64{-m, -m}, []float64{1, -1}, -m},
	} {
		t.Run(tc.name, func(t *testing.T) {
			check(t, tc.r, tc.rf, sharpe.Options{}, tc.want, 0)
			checkOracle(t, tc.r, tc.rf, sharpe.Options{})
		})
	}
}

// TestSharpe_QuantizationShiftBoundaries protects both exact scaling directions,
// the zero-shift transition, and the largest admitted binary64 shifts.
//
// Construction:
//   - Two identical returns x and risk-free values +1 and -1 give exact excess x-1 and x+1.
//   - Their population mean is x and standard deviation is exactly 1, even at extreme x.
//   - Explicit powers-of-four annualization factors move the root between adjacent lattices.
//
// AI-Hints:
//   - Keep the risk-free operands separate; pre-subtracting them in float64 destroys this fixture.
//   - Check the complete public result and independently certify both rounded outputs.
func TestSharpe_QuantizationShiftBoundaries(t *testing.T) {
	// The exact ratio is x, so these powers select units -1, 0 and +1 respectively.
	below := math.Ldexp(1, 51)
	at := math.Ldexp(1, 52)
	above := math.Ldexp(1, 53)
	smallest := math.SmallestNonzeroFloat64 // Unit -1074: maximum numerator shift.
	largest := math.MaxFloat64              // Unit 971: maximum denominator shift.
	for _, tc := range []struct {
		name         string
		x, k, annual float64
	}{
		{"negative unit to zero", below, 4, at},
		{"zero unit to positive", at, 4, above},
		{"positive unit to zero", above, .25, at},
		{"zero unit to negative", at, .25, below},
		{"negative score crossing zero unit", -at, 4, -above},
		{"maximum numerator shift", smallest, 1, smallest},
		{"maximum numerator shift negative score", -smallest, 1, -smallest},
		{"maximum denominator shift", largest, 1, largest},
		{"maximum denominator shift negative score", -largest, 1, -largest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Preserve the tiny exact spread through separate binary64 operands.
			r, rf := []float64{tc.x, tc.x}, []float64{1, -1}
			// Select the population divisor and the explicit scaling factor.
			o := sharpe.Options{DDOF: sharpe.DDOFPopulation, PeriodsPerYear: tc.k}
			check(t, r, rf, o, tc.x, tc.annual) // Exact expected bits, flags, reason and count.
			checkOracle(t, r, rf, o)            // Independent rational deviations and root certification.
		})
	}
}

// TestSharpe_ExactRangeBoundary rejects mathematical overflow even when RN64 would be finite.
func TestSharpe_ExactRangeBoundary(t *testing.T) {
	m := math.MaxFloat64
	for _, tc := range []struct {
		r, rf []float64
		o     sharpe.Options
	}{
		{[]float64{m, m}, []float64{0, -2}, sharpe.Options{}},
		{[]float64{-m, -m}, []float64{0, 2}, sharpe.Options{}},
		{[]float64{m, m}, []float64{1, -1}, sharpe.Options{PeriodsPerYear: math.Nextafter(1, 2)}},
		{[]float64{m, m}, []float64{0, -2}, sharpe.Options{PeriodsPerYear: math.SmallestNonzeroFloat64}},
	} {
		checkOracle(t, tc.r, tc.rf, tc.o)
	}
}

// TestSharpe_AnnualizationIndependent verifies that rounded zero and scaled nonzero can coexist.
func TestSharpe_AnnualizationIndependent(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	for _, sign := range []float64{1, -1} {
		r := []float64{2, -2}
		rf := []float64{-sign * s, -sign * s}
		o := sharpe.Options{PeriodsPerYear: 4}
		check(t, r, rf, o, 0, sign*s)
		checkOracle(t, r, rf, o)
	}
	for _, k := range []float64{math.SmallestNonzeroFloat64, .25, 1, 2, 12, 252, math.MaxFloat64} {
		checkOracle(t, []float64{1, 2, 3}, []float64{0, 0, 0}, sharpe.Options{DDOF: 1, PeriodsPerYear: k})
	}
}

// TestSharpe_OracleMixedExponentGrid compares reproducible arbitrary finite bit patterns.
// Cancellation, exact zero and wide spreads are not judged with a relative tolerance.
func TestSharpe_OracleMixedExponentGrid(t *testing.T) {
	rng := rand.New(rand.NewSource(3709)) // Fixed offline fixture seed; not cryptographic randomness.
	for i := 0; i < 96; i++ {
		n := 2 + i%5
		r, rf := make([]float64, n), make([]float64, n)
		for j := range r {
			r[j] = math.Float64frombits(rng.Uint64())
			rf[j] = math.Float64frombits(rng.Uint64())
			if math.IsNaN(r[j]) || math.IsInf(r[j], 0) {
				r[j] = 0
			}
			if math.IsNaN(rf[j]) || math.IsInf(rf[j], 0) {
				rf[j] = 0
			}
		}
		k := math.Ldexp(1, (i*23)%2098-1074) // Small and ordinary factors; wide endpoints have separate cases.
		checkOracle(t, r, rf, sharpe.Options{DDOF: i % 2, PeriodsPerYear: k})
	}
}

// TestSharpe_ReportFixtures independently verifies the actual daily and monthly
// example datasets before their formatted values are used as executable evidence.
func TestSharpe_ReportFixtures(t *testing.T) {
	baseline, candidate, funding := dailyStrategyFixture()
	for _, r := range [][]float64{baseline, candidate} {
		checkOracle(t, r, funding, sharpe.Options{DDOF: sharpe.DDOFSample, PeriodsPerYear: 252})
	}
	monthly := monthlyFundingProxy()
	for _, fund := range monthlyFundFixture() {
		r, rf, err := matchedMonthlyPairs(fund, monthly)
		if err != nil {
			t.Fatal(err)
		}
		checkOracle(t, r, rf, sharpe.Options{DDOF: sharpe.DDOFSample, PeriodsPerYear: 12})
	}
}
