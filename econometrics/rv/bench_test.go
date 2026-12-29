// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv_test measures the public computation on fixed regular grids.
// This file separates scheduled rows, ready rows and allocation traffic.
package rv_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/econometrics/rv"
)

// BenchmarkCompute measures full admission and publication, excluding fixture construction.
// Dense normal returns provide a baseline; dense mixed returns isolate exponent cost.
// Frequent gaps prevent long windows from maturing; sparse gaps allow them to mature.
// AI-Hints: ns/ready divides the full call cost by ready rows; it is not an isolated kernel timing.
func BenchmarkCompute(b *testing.B) {
	const (
		dayRows        = 288
		longRows       = 10_080
		hourWindow     = 12
		frequentGap    = 97
		sparseGap      = 521
		exponentStride = 31
		patternLength  = 19
		patternCenter  = 9
		returnScale    = 0.0001
	)
	regimes := []struct {
		name     string
		gapEvery int
		mixed    bool
	}{
		{"gap0", 0, false},
		{"gap97", frequentGap, true},
		{"gap521normal", sparseGap, false},
		{"gap0mixed", 0, true},
	}
	for _, n := range []int{dayRows, longRows, rv.MaxRows} {
		for _, w := range []int{hourWindow, dayRows, math.MaxInt} {
			for _, regime := range regimes {
				b.Run(fmt.Sprintf("n%d/w%d/%s", n, w, regime.name), func(b *testing.B) {
					rows := make([]rv.Observation, n)
					ready, gaps, count := 0, 0, 0
					for i := range rows {
						valid := regime.gapEvery == 0 || i%regime.gapEvery != 0
						x := float64(i%patternLength-patternCenter) * returnScale
						if regime.mixed && i%exponentStride == 0 {
							x = math.SmallestNonzeroFloat64
						}
						rows[i] = rv.Observation{EndNS: int64(i + 1), LogReturn: x, Valid: valid}
						if !valid {
							gaps++
							count = 0
						} else if count < w {
							count++
						}
						if count == w {
							ready++
						}
					}
					ctx := context.Background()
					opts := rv.Options{CadenceNS: 1, Window: w}
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if _, err := rv.Compute(ctx, rows, opts); err != nil {
							b.Fatal(err)
						}
					}
					b.StopTimer()
					elapsed := float64(b.Elapsed().Nanoseconds()) / float64(b.N)
					b.ReportMetric(elapsed/float64(n), "ns/input")
					if ready > 0 {
						b.ReportMetric(elapsed/float64(ready), "ns/ready")
					}
					b.ReportMetric(float64(gaps)/float64(n)*100, "gap%")
					b.ReportMetric(float64(ready)/float64(n)*100, "ready%")
				})
			}
		}
	}
}
