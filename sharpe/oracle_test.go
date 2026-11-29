// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test exercises independent exact-rational numerical evidence.
// The oracle lives in test_helper_test.go and never calls the production kernel.
package sharpe_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/sharpe"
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
