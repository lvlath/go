// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Benchmarks measure the complete public call, not only its scan. All rows
// and query coordinates are prepared outside timing. ns/row uses n observation
// rows as its denominator; ns/item uses n+q to expose query-density effects.
package asof_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/timeseries/asof"
)

// benchmarkJoin measures canonical admission, selection, and publication together.
// It prepares the requested shape and independent witnesses outside the timer;
// only complete successful calls are measured, with allocation and row metrics.
func benchmarkJoin(b *testing.B, n, q int, revisions bool) {
	observations, queries := clockFixture(n, q, revisions)
	opts := limits(3, n, q)
	ctx := context.Background()
	// Fail fast if the fixture shape, eligibility or public contract is wrong.
	result, err := asof.Join(ctx, observations, queries, opts)
	if err != nil || result == nil || result.Consumed != n || len(result.Matches) != q {
		b.Fatalf("invalid benchmark fixture: %v", err)
	}
	// Check independent anchors, including the final full-prefix witness.
	for _, i := range []int{0, q / 2, q - 1} {
		want, _ := slowMatch(observations, queries[i].DecisionNS, opts.MaxAgeNS)
		if result.Matches[i] != want {
			b.Fatalf("fixture witness %d: got %+v want %+v", i, result.Matches[i], want)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err = asof.Join(ctx, observations, queries, opts)
		if err != nil || result == nil || result.Consumed != n {
			b.Fatalf("join: %v", err)
		}
	}
	b.StopTimer()
	nsPerOp := float64(b.Elapsed().Nanoseconds()) / float64(b.N)
	b.ReportMetric(nsPerOp/float64(n), "ns/row")
	b.ReportMetric(nsPerOp/float64(n+q), "ns/item")
}

// BenchmarkJoin crosses the three target sizes, two query densities and two
// revision shares (0% and 50% of all rows are later versions of prior events).
func BenchmarkJoin(b *testing.B) {
	for _, n := range []int{1024, 86400, 1_000_000} {
		for _, q := range []int{n, max(1, n/300)} {
			for _, revisions := range []bool{false, true} {
				share := 0
				if revisions {
					share = 50
				}
				b.Run(fmt.Sprintf("n=%d/q=%d/rev=%dpc", n, q, share), func(b *testing.B) { benchmarkJoin(b, n, q, revisions) })
			}
		}
	}
}

// BenchmarkJoinScaling isolates doubling n and q at fixed density and revision
// mix. It is observational evidence, not a flaky wall-clock test assertion.
func BenchmarkJoinScaling(b *testing.B) {
	for _, n := range []int{250_000, 500_000, 1_000_000} {
		b.Run(fmt.Sprintf("dense/n=%d", n), func(b *testing.B) { benchmarkJoin(b, n, n, true) })
		b.Run(fmt.Sprintf("sparse/n=%d", n), func(b *testing.B) { benchmarkJoin(b, n, max(1, n/300), true) })
	}
}
