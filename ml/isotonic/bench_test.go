// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic_test measures stage cost separately from fixture preparation.
package isotonic_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/ml/isotonic"
)

// BenchmarkStages separates sorting, grouped pooling and the full fit.
// Each unique knot has two rows so its exact frequency can be controlled.
func BenchmarkStages(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{1024, 65536, 1000000} {
		for _, profile := range []string{"equal", "increasing", "alternating", "decreasing"} {
			k := n / 2
			r := make([]isotonic.Observation, n)
			for i := 0; i < k; i++ {
				p := 1
				switch profile {
				case "increasing":
					p = i + 1
				case "decreasing":
					p = k - i
				case "alternating":
					p = 1 + (i%2)*(k-1)
				}
				r[2*i] = isotonic.Observation{Score: float64(k - i), Label: 1, Count: uint64(p)}
				r[2*i+1] = isotonic.Observation{Score: float64(k - i), Count: uint64(k + 1 - p)}
			}
			// Reverse score ranks so increasing/decreasing describe sorted frequencies.
			for i := range r {
				r[i].Score = -r[i].Score * 2
			}
			f, e := isotonic.Fit(ctx, r)
			if e != nil {
				b.Fatal(e)
			}
			order, e := isotonic.OrderRowsForTest(ctx, r)
			if e != nil {
				b.Fatal(e)
			}
			bs, e := f.Blocks()
			if e != nil {
				b.Fatal(e)
			}
			actualKnots := 0
			for _, block := range bs {
				actualKnots += block.Knots
			}
			if actualKnots != k {
				b.Fatalf("knots=%d want %d", actualKnots, k)
			}
			want := 1
			if profile == "increasing" {
				want = k
			} else if profile == "alternating" {
				want = 3
				if k == 2 {
					want = 2
				}
			}
			if len(bs) != want {
				b.Fatalf("%s: B=%d want %d", profile, len(bs), want)
			}
			name := fmt.Sprintf("%d/%s", n, profile)
			for _, stage := range []string{"sort", "pool", "fit"} {
				b.Run(name+"/"+stage, func(b *testing.B) {
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						var e error
						switch stage {
						case "sort":
							_, e = isotonic.OrderRowsForTest(ctx, r)
						case "pool":
							_, _, e = isotonic.PoolForTest(ctx, r, order)
						case "fit":
							_, e = isotonic.Fit(ctx, r)
						}
						if e != nil {
							b.Fatal(e)
						}
					}
					b.ReportMetric(float64(k), "knots")
					b.ReportMetric(float64(want), "blocks")
				})
			}
			{
				// Single-plateau regimes measure the ordinary fast path; others measure a strict gap.
				score := bs[0].Low
				query := "plateau"
				if len(bs) > 1 {
					score = bs[0].High + 1
					query = "gap"
				}
				for _, mode := range []isotonic.Interpolation{isotonic.StepLeft, isotonic.Linear} {
					b.Run(fmt.Sprintf("%s/predict-%s-%d", name, query, mode), func(b *testing.B) {
						p, e := f.Predict(score, mode, isotonic.Reject)
						if e != nil || (p.LowerBlock == p.UpperBlock) != (len(bs) == 1) {
							b.Fatal(p, e)
						}
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							if _, e := f.Predict(score, mode, isotonic.Reject); e != nil {
								b.Fatal(e)
							}
						}
						b.ReportMetric(float64(want), "blocks")
						b.ReportMetric(float64(k), "knots")
					})
				}
			}
		}
	}
}
