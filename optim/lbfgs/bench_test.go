// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test benchmarks public solve regimes without exposing private history.
// All setup and independent admission checks finish before ResetTimer.
package lbfgs_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

// benchmarkSolve measures one complete public invocation per operation.
// The baseline verifies success and determines whether the ring really fills;
// the timed loop contains no fixture generation, result copies or reporting.
func benchmarkSolve(b *testing.B, start []float64, fn lbfgs.Objective, plan lbfgs.Plan) {
	ctx := context.Background()
	baseline, err := lbfgs.Minimize(ctx, start, fn, plan)
	if err != nil {
		b.Fatalf("benchmark admission: %v", err)
	}
	if baseline.GradientInf > plan.GradInfTol {
		b.Fatal("baseline is not stationary")
	}
	retained := min(plan.History, baseline.Iterations-baseline.SkippedPairs)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := lbfgs.Minimize(ctx, start, fn, plan)
		if err != nil || result.IsNil() {
			b.Fatalf("solve failed: %v", err)
		}
	}
	b.StopTimer()
	// Deterministic fixed fixture: these counters describe each measured solve.
	b.ReportMetric(float64(baseline.Evaluations), "evaluations/op")
	b.ReportMetric(float64(baseline.Iterations), "iterations/op")
	b.ReportMetric(float64(retained), "retained-pairs/op")
}

// BenchmarkFullSolve loads a well-conditioned diagonal quadratic, including
// admission, initial evaluation, ring allocation, search and publication.
func BenchmarkFullSolve(b *testing.B) {
	for _, d := range []int{8, 128, 4096} {
		for _, m := range []int{1, 8, 32} {
			b.Run(fmt.Sprintf("d=%d/m=%d", d, m), func(b *testing.B) {
				start, weights, target := make([]float64, d), make([]float64, d), make([]float64, d)
				for i := range weights {
					weights[i] = 1 + float64(i%7)/2
					target[i] = 1 + float64(i%5)/8
				}
				p := profile()
				p.History = m
				benchmarkSolve(b, start, diagonal(weights, target), p)
			})
		}
	}
}

// BenchmarkHistoryLoadedSolve stresses repeated two-loop traversal on a
// diagonally anisotropic objective with a cheap O(d) callback. This remains
// an end-to-end measurement, not a claim of isolated private-kernel timing.
// The retained-pairs metric exposes partial ring occupancy on small dimensions.
func BenchmarkHistoryLoadedSolve(b *testing.B) {
	for _, d := range []int{8, 128, 4096} {
		for _, m := range []int{1, 8, 32} {
			b.Run(fmt.Sprintf("d=%d/m=%d", d, m), func(b *testing.B) {
				start, weights, target := make([]float64, d), make([]float64, d), make([]float64, d)
				for i := range weights {
					weights[i] = math.Pow(100, float64(i%17)/16)
					target[i] = 1 + float64(i%5)/8
				}
				p := profile()
				p.History = m
				p.MaxIterations = 2000
				p.MaxEvaluations = 20001
				p.MaxTrials = 80
				p.MaxStep = 1 << 30
				benchmarkSolve(b, start, diagonal(weights, target), p)
			})
		}
	}
}

// BenchmarkStationaryAdmission measures validation, copying, poisoning and the
// initial norm scan without allocating ring or trial buffers.
func BenchmarkStationaryAdmission(b *testing.B) {
	for _, d := range []int{8, 128, 4096} {
		b.Run(fmt.Sprintf("d=%d", d), func(b *testing.B) {
			start := make([]float64, d)
			p := profile()
			p.MaxEvaluations = 1
			fn := func(_ context.Context, _, g []float64) (float64, error) { clear(g); return 0, nil }
			benchmarkSolve(b, start, fn, p)
		})
	}
}

// BenchmarkWideDot uses a successful solve whose first trial derivative requires
// exact cancellation of two overflowing products. The next midpoint is stationary.
// A three-coordinate objective isolates the extra allocation regime of math/big.Rat.
func BenchmarkWideDot(b *testing.B) {
	p := profile()
	p.C2 = .1
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		switch x[0] {
		case 0:
			g[0], g[1], g[2] = -2, 2, -1
			return 10, nil
		case 2:
			g[0], g[1], g[2] = 1e308, 1e308, 1
			return 8, nil
		default:
			clear(g)
			return 0, nil
		}
	}
	benchmarkSolve(b, make([]float64, 3), fn, p)
}
