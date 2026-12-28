// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test verifies tree structure against a direct row-partition oracle.
// The oracle never consumes production bin codes, histograms, or private accumulators.
package gbdt_test

import (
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

// TestExhaustiveOrderedBinaryOracle covers every ordered matrix on the finite
// alphabet {0,1} through 6x3, with every nonconstant label assignment. The full
// domain includes 16,252,928 fits for the largest shape alone; short mode keeps
// the representative suite above for routine race and local iteration.
func TestExhaustiveOrderedBinaryOracle(t *testing.T) {
	if testing.Short() {
		t.Skip("full ordered binary domain; run without -short")
	}
	for n := 2; n <= oracleLimit; n++ {
		for cols := 1; cols <= 3; cols++ {
			d := gbdt.Data{Rows: n, Cols: cols, X: make([]float64, n*cols), Y: make([]uint8, n)}
			p := gbdt.Plan{Rounds: 1, Depth: 2, Bins: 3, MinLeaf: 1, Lambda: 1, LearnRate: 1, MaxCells: 64, MaxNodes: 7}
			var tables [oracleLimit + 1]referenceTable
			for ones := 1; ones < n; ones++ {
				tables[ones] = referenceGroups(n, ones, p.Lambda)
			}
			for pattern := 0; pattern < 1<<(n*cols); pattern++ {
				for i := range d.X {
					d.X[i] = float64((pattern >> i) & 1)
				}
				auditLabels(t, d, p, &tables, false)
			}
		}
	}
}
