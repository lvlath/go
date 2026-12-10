// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test verifies exact arithmetic and causality with a direct historical oracle.
// The oracle neither invokes pivots.Stream nor reproduces the production fixed-word arithmetic.
package doubleturn_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// TestDoubleTurn_PrefixOracleParity exhausts ternary short histories and tests every prefix.
func TestDoubleTurn_PrefixOracleParity(t *testing.T) {
	o := goldenOptions()
	o.Tolerance = .5
	o.MinDepth = .125
	const n = 7
	x := make([]float64, n)
	for code := 0; code < 2187; code++ {
		q := code
		for i := range x {
			x[i] = float64(1 + q%3)
			q /= 3
		}
		for k := 0; k <= n; k++ {
			mustEvents(t, mustDetect(t, x[:k], nil, o), oracleLedger(x[:k], nil, o))
		}
	}
}

// TestDoubleTurn_OracleRandomized stresses asymmetric windows, gaps, ties and binary64 extremes.
func TestDoubleTurn_OracleRandomized(t *testing.T) {
	rng := rand.New(rand.NewSource(4416))
	for trial := 0; trial < 600; trial++ {
		o := goldenOptions()
		o.Pivots = pivots.Options{Left: 1 + rng.Intn(4), Right: 1 + rng.Intn(4)}
		o.MaxSeparation = 20
		o.MaxWait = int64(1 + rng.Intn(12))
		o.Tolerance = []float64{0, .125, .5, math.Nextafter(1, 0)}[rng.Intn(4)]
		o.MinDepth = []float64{math.SmallestNonzeroFloat64, .125, .5, math.Nextafter(1, 0)}[rng.Intn(4)]
		x := make([]float64, 30+rng.Intn(30))
		mask := make([]bool, len(x))
		for i := range x {
			mask[i] = rng.Intn(13) != 0
			if trial%3 == 0 {
				x[i] = math.Ldexp(float64(1+rng.Intn(8)), rng.Intn(2090)-1074)
				if math.IsInf(x[i], 0) {
					x[i] = math.MaxFloat64
				}
			} else {
				x[i] = float64(1 + rng.Intn(16))
			}
			if !mask[i] {
				x[i] = math.NaN()
			}
		}
		want := oracleLedger(x, mask, o)
		mustEvents(t, mustDetect(t, x, mask, o), want)
		mustEvents(t, feed(t, mustNew(t, o), x, mask), want)
		cut := rng.Intn(len(x) + 1)
		mustEvents(t, mustDetect(t, x[:cut], mask[:cut], o), oracleLedger(x[:cut], mask[:cut], o))
	}
}

// TestDoubleTurn_NeighboringBinary64Policies exercises rounded threshold neighbors across many price scales.
// The oracle decides the admitted event exactly; the generated threshold values are merely test inputs.
func TestDoubleTurn_NeighboringBinary64Policies(t *testing.T) {
	rng := rand.New(rand.NewSource(44160))
	for trial := 0; trial < 256; trial++ {
		exp := rng.Intn(2001) - 1000
		a := math.Ldexp(1+rng.Float64(), exp)
		c := math.Ldexp(1+rng.Float64(), exp)
		hi, lo := max(a, c), min(a, c)
		for _, top := range []bool{true, false} {
			var x []float64
			var depthHi, depthLo float64
			if top {
				neck := lo * .625
				x = []float64{a * .75, a, neck, c, (neck + c) / 2, neck * .75}
				depthHi, depthLo = lo, neck
			} else {
				neck := hi * 1.5
				x = []float64{a * 1.25, a, neck, c, (neck + c) / 2, neck * 1.125}
				depthHi, depthLo = neck, hi
			}
			tol, depth := rationalThreshold(hi, lo), rationalThreshold(depthHi, depthLo)
			for _, tolPolicy := range []float64{math.Nextafter(tol, 0), tol, math.Nextafter(tol, 1)} {
				for _, depthPolicy := range []float64{math.Nextafter(depth, 0), depth, math.Nextafter(depth, 1)} {
					o := goldenOptions()
					o.Tolerance = tolPolicy
					o.MinDepth = depthPolicy
					mustEvents(t, mustDetect(t, x, nil, o), oracleLedger(x, nil, o))
				}
			}
		}
	}
}
