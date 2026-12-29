// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import (
	"context"
	"fmt"
	"testing"
)

// BenchmarkStages separates sorting, grouped pooling and the full fit.
// Each unique knot has two rows so its exact frequency can be controlled.
func BenchmarkStages(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{1024, 65536, 1000000} {
		for _, profile := range []string{"equal", "increasing", "alternating", "decreasing"} {
			k := n / 2
			r := make([]Observation, n)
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
				r[2*i] = Observation{Score: float64(k - i), Label: 1, Count: uint64(p)}
				r[2*i+1] = Observation{Score: float64(k - i), Count: uint64(k + 1 - p)}
			}
			// Reverse score ranks so increasing/decreasing describe sorted frequencies.
			for i := range r {
				r[i].Score = -r[i].Score * 2
			}
			f, e := Fit(ctx, r)
			if e != nil {
				b.Fatal(e)
			}
			order, e := orderRows(ctx, r)
			if e != nil {
				b.Fatal(e)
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
			if len(f.blocks) != want {
				b.Fatalf("%s: B=%d want %d", profile, len(f.blocks), want)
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
							_, e = orderRows(ctx, r)
						case "pool":
							_, _, e = pool(ctx, r, order)
						case "fit":
							_, e = Fit(ctx, r)
						}
						if e != nil {
							b.Fatal(e)
						}
					}
					b.ReportMetric(float64(k), "knots")
					b.ReportMetric(float64(want), "blocks")
				})
			}
			if len(f.blocks) > 1 {
				score := f.blocks[0].High + 1
				for _, mode := range []Interpolation{StepLeft, Linear} {
					b.Run(fmt.Sprintf("%s/predict-%d", name, mode), func(b *testing.B) {
						p, e := f.Predict(score, mode, Reject)
						if e != nil || p.LowerBlock == p.UpperBlock {
							b.Fatal(p, e)
						}
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							if _, e := f.Predict(score, mode, Reject); e != nil {
								b.Fatal(e)
							}
						}
						b.ReportMetric(float64(want), "blocks")
					})
				}
			}
		}
	}
}
