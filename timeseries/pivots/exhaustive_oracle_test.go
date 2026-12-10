// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// AI-Hint: masked values must never influence a window or compress its indices.
package pivots_test

import (
	"context"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// TestPivots_TernaryExhaustiveOracle compares all 335923 ternary-word/mask pairs
// of lengths 0..7, all positive shoulders with W<=n+1, and two independent oracles.
func TestPivots_TernaryExhaustiveOracle(t *testing.T) {
	ctx := context.Background()
	words := 1
	for n := 0; n <= 7; n++ {
		x := make([]float64, n)
		m := make([]bool, n)
		for code := 0; code < words; code++ {
			v := code
			for k := range x {
				x[k] = float64(v%3 - 1)
				v /= 3
			}
			for bits := 0; bits < 1<<n; bits++ {
				for k := range m {
					m[k] = bits&(1<<k) != 0
				}
				for l := 1; l <= max(1, n-1); l++ {
					for r := 1; r <= max(1, n-l); r++ {
						o := pivots.Options{Left: l, Right: r}
						want := oracle(x, m, o)
						got, err := pivots.Detect(ctx, x, m, o)
						if err != nil {
							t.Fatal(err)
						}
						mustEvents(t, got, want)
						var expected []pivots.Event
						for j := range x {
							expected = append(expected, timeOracle(x, m, o, j)...)
						}
						mustEvents(t, got, expected)
					}
				}
			}
		}
		words *= 3
	}
}

// TestPivots_ExhaustiveContinuation covers all 21845 observationally distinct
// words (three valid values plus a gap) and every prefix/cut. The batch test
// above separately proves independence from every masked ternary payload.
func TestPivots_ExhaustiveContinuation(t *testing.T) {
	ctx := context.Background()
	words := 1
	for n := 0; n <= 7; n++ {
		x := make([]float64, n)
		m := make([]bool, n)
		for code := 0; code < words; code++ {
			v := code
			for k := range x {
				digit := v % 4
				m[k] = digit != 3
				x[k] = float64(digit - 1)
				v /= 4
			}
			for l := 1; l <= max(1, n-1); l++ {
				for r := 1; r <= max(1, n-l); r++ {
					checkCuts(ctx, t, x, m, pivots.Options{Left: l, Right: r})
				}
			}
		}
		words *= 4
	}
}
