// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test measures sparse batch publication and warmed streaming transitions.
// AI-Hints: setup and correctness probes are excluded from the timed loops.
package doubleturn_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/doubleturn"
)

const benchmarkBars = 100_000

// BenchmarkDetectResult_100k measures the canonical two-pass detector under three window regimes.
func BenchmarkDetectResult_100k(b *testing.B) {
	for _, shoulder := range []int{1, 5, 64} {
		b.Run(fmt.Sprintf("shoulder_%d", shoulder), func(b *testing.B) {
			x, mask, o := benchmarkMarket(benchmarkBars, shoulder)
			ctx := context.Background()
			probe, err := doubleturn.DetectResult(ctx, x, mask, o)
			if err != nil || probe.IsNil() || len(probe.Events) == 0 {
				b.Fatalf("invalid benchmark fixture: %v", err)
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(x)) * 8)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				r, err := doubleturn.DetectResult(ctx, x, mask, o)
				if err != nil || len(r.Events) != len(probe.Events) {
					b.Fatalf("detection failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkStreamPush_100k measures 100k accepted grid coordinates after warming the nested buffers.
func BenchmarkStreamPush_100k(b *testing.B) {
	for _, shoulder := range []int{1, 5, 64} {
		b.Run(fmt.Sprintf("shoulder_%d", shoulder), func(b *testing.B) {
			x, mask, o := benchmarkMarket(benchmarkBars, shoulder)
			s := mustNew(b, o)
			// Warm the real queue occupancy; the block ends in a gap and resets the logical segment.
			if len(feed(b, s, x, mask)) == 0 {
				b.Fatal("fixture emitted no events")
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(x)) * 8)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for j, v := range x {
					if _, _, err := s.Push(v, mask[j]); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}

// TestDoubleTurn_SteadyStateAllocations guards both ordinary and exact-equality paths against heap growth.
func TestDoubleTurn_SteadyStateAllocations(t *testing.T) {
	o := goldenOptions()
	o.Tolerance = .25
	o.MinDepth = .5
	s := mustNew(t, o)
	x := []float64{6, 8, 3, 6, 4, 2, 0, 9, 6, 16, 8, 12, 17, 0}
	// Warm every occupancy that the identical repeated workload will later exercise.
	for _, v := range x {
		mustPush(t, s, v, v > 0)
	}
	allocs := testing.AllocsPerRun(1000, func() {
		for _, v := range x {
			_, _, err := s.Push(v, v > 0)
			if err != nil {
				t.Fatal(err)
			}
		}
	})
	if allocs != 0 {
		t.Fatalf("steady-state allocated %g times per 14 observations", allocs)
	}
}
