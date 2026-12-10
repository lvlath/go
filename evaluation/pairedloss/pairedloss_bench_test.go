// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File pairedloss_bench_test.go measures successful trace and summary-only workloads.
package pairedloss_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

const benchmarkRows = 4096

func BenchmarkScore(b *testing.B) {
	for _, tc := range []struct {
		name    string
		extreme bool
	}{{"ordinary", false}, {"wide_equal_losses", true}} {
		b.Run(tc.name, func(b *testing.B) {
			y, m, base := make([]float64, benchmarkRows), make([]float64, benchmarkRows), make([]float64, benchmarkRows)
			for i := range y {
				if tc.extreme {
					if i%2 == 0 {
						y[i], m[i], base[i] = -math.MaxFloat64, math.MaxFloat64, math.MaxFloat64
					}
				} else {
					y[i] = float64(i%31-15) / 1024
					m[i] = y[i] * .5
				}
			}
			ctx := context.Background()
			_, err := pairedloss.Score(ctx, y, m, base, nil, nil, nil)
			mustOK(b, err)
			b.ReportAllocs()
			b.SetBytes(benchmarkRows * 24)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := pairedloss.Score(ctx, y, m, base, nil, nil, nil)
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkAccumulatorAdd(b *testing.B) {
	for _, tc := range []struct {
		name string
		row  pairedloss.Row
	}{{"ordinary", allValid(.015625, .0078125, 0)}, {"wide_loss", allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64)}} {
		b.Run(tc.name, func(b *testing.B) {
			var a pairedloss.Accumulator
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := a.Add(tc.row); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestAddDoesNotAllocate(t *testing.T) {
	for _, row := range []pairedloss.Row{allValid(.015625, .0078125, 0), allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64), {}} {
		var a pairedloss.Accumulator
		// AllocsPerRun performs one untimed warm-up; report unexpected errors outside the closure.
		var err error
		allocs := testing.AllocsPerRun(1000, func() { err = a.Add(row) })
		mustOK(t, err)
		if allocs != 0 {
			t.Fatalf("Add allocations=%v", allocs)
		}
	}
}

// BenchmarkSummarizeRows isolates report-only work from the trace allocation cost.
// Both regimes use finite means, including rows with individually wide losses.
func BenchmarkSummarizeRows(b *testing.B) {
	for _, extreme := range []bool{false, true} {
		name := "ordinary"
		if extreme {
			name = "wide_equal_losses"
		}
		b.Run(name, func(b *testing.B) {
			rows := make([]pairedloss.Row, benchmarkRows)
			for i := range rows {
				if extreme && i%2 == 0 {
					rows[i] = allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64)
				} else if extreme {
					rows[i] = allValid(0, 0, 0)
				} else {
					v := float64(i%31-15) / 1024
					rows[i] = allValid(v, v*.5, 0)
				}
			}
			ctx := context.Background()
			_, err := pairedloss.SummarizeRows(ctx, rows)
			mustOK(b, err)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := pairedloss.SummarizeRows(ctx, rows); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestSummaryAndChunkNoAllocations anchors the absence of input-sized scratch.
func TestSummaryAndChunkNoAllocations(t *testing.T) {
	rows := []pairedloss.Row{allValid(1, .5, 0), {}, allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64), allValid(0, 0, 0)}
	ctx := context.Background()
	var err error
	var a pairedloss.Accumulator
	if got := testing.AllocsPerRun(100, func() { _, err = pairedloss.SummarizeRows(ctx, rows) }); got != 0 {
		t.Fatalf("summary allocations=%v", got)
	}
	mustOK(t, err)
	if got := testing.AllocsPerRun(100, func() { err = a.AddRows(ctx, rows) }); got != 0 {
		t.Fatalf("chunk allocations=%v", got)
	}
	mustOK(t, err)
}
