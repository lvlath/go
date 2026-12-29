// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test verifies tree structure against a direct row-partition oracle.
// The oracle never consumes production bin codes, histograms, or private accumulators.
package gbdt_test

import (
	"flag"
	"testing"

	"github.com/lvlath/go/ml/gbdt"
)

// TestIndependentOracle exercises all binary row multisets through 6x3, every
// nonconstant label assignment on each matrix, in canonical
// row order. It also audits reversed balanced, multi-valued threshold grids. This is a
// bounded exhaustive representative suite, not an assertion about arbitrary floats.
func TestIndependentOracle(t *testing.T) {
	for n := 2; n <= oracleLimit; n++ {
		for cols := 1; cols <= 3; cols++ {
			d := gbdt.Data{Rows: n, Cols: cols, X: make([]float64, n*cols), Y: make([]uint8, n)}
			p := gbdt.Plan{Rounds: 1, Depth: 2, Bins: 3, MinLeaf: 1, Lambda: 1, LearnRate: 1, MaxCells: 64, MaxNodes: 7}
			var tables [oracleLimit + 1]referenceTable
			for ones := 1; ones < n; ones++ {
				tables[ones] = referenceGroups(n, ones, p.Lambda)
			}
			var fill func(int, int)
			fill = func(row, minimum int) {
				if row == n {
					auditLabels(t, d, p, &tables, false)
					return
				}
				for value := minimum; value < 1<<cols; value++ {
					for c := 0; c < cols; c++ {
						d.X[row*cols+c] = float64((value >> c) & 1)
					}
					fill(row+1, value)
				}
			}
			fill(0, 0)
			// Nonmonotone fixtures protect stable partition and repeated quantile boundaries.
			for k := 0; k < 17; k++ {
				for i := range d.X {
					d.X[i] = float64((i*7+k*11+i/cols)%5 - 2)
				}
				for i := 0; i < n/2; i++ {
					for c := 0; c < cols; c++ {
						a, b := i*cols+c, (n-1-i)*cols+c
						d.X[a], d.X[b] = d.X[b], d.X[a]
					}
				}
				if n%2 == 0 {
					auditLabels(t, d, p, &tables, true)
				}
			}
		}
	}
}

// exhaustiveOrdered enables the expensive, complete ordered binary domain.
// It is deliberately opt-in, so a routine full-module or race run remains useful.
var exhaustiveOrdered = flag.Bool("gbdt.exhaustive", false, "audit every ordered binary matrix through 6x3")

// TestOrderedBinaryOracleSmall exhausts the ordered binary domain through 4x3.
// Unlike the row-multiset audit, this independently visits every original row order.
// It is mandatory on ordinary and short runs, including race-instrumented runs.
func TestOrderedBinaryOracleSmall(t *testing.T) {
	auditOrderedBinary(t, 4, false)
}

// TestExhaustiveOrderedBinaryOracle covers every ordered matrix on the finite
// alphabet {0,1} through 6x3, with every nonconstant label assignment.
// Independent shards own their fixtures and use the Go test runner's bounded
// parallelism. The algorithm itself remains serial. Run explicitly:
//
//	go test ./ml/gbdt -run '^TestExhaustiveOrderedBinaryOracle$' -count=1 -args -gbdt.exhaustive
//
// This deliberately does not enumerate the infinite binary64 feature domain.
func TestExhaustiveOrderedBinaryOracle(t *testing.T) {
	if !*exhaustiveOrdered {
		t.Skip("extended ordered domain; enable -args -gbdt.exhaustive")
	}
	auditOrderedBinary(t, oracleLimit, true)
}

// TestMultiRoundOracle checks more than a first-round tree or a self-replayed loss.
// Repeated, unsorted binary observations and mixed outcomes require later trees to
// consume updated derivatives. The direct oracle derives all margins independently.
func TestMultiRoundOracle(t *testing.T) {
	d := gbdt.Data{Rows: 16, Cols: 3, X: []float64{
		1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1,
		1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1,
		0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1,
		0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1,
	}, Y: []uint8{1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1}}
	for _, tc := range []struct {
		name string
		plan gbdt.Plan
	}{
		{"stumps", gbdt.Plan{Rounds: 5, Depth: 1, Bins: 4, MinLeaf: 1, LearnRate: 0.25, Lambda: 0.5, MaxCells: 48, MaxNodes: 15}},
		{"depthTwo", gbdt.Plan{Rounds: 4, Depth: 2, Bins: 8, MinLeaf: 2, LearnRate: 0.4, Lambda: 1, MaxCells: 48, MaxNodes: 28}},
		{"depthFour", gbdt.Plan{Rounds: 4, Depth: 4, Bins: 256, MinLeaf: 2, LearnRate: 0.7, Lambda: 0.75, MinGain: 0.01, MaxCells: 48, MaxNodes: 124}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			auditBoosting(t, d, tc.plan)
		})
	}
}
