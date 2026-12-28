// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage_test

import (
	"context"
	"errors"
	"fmt"
	fp "github.com/lvlath/go/evaluation/firstpassage"
	"testing"
)

func BenchmarkEvaluate(b *testing.B) {
	for _, n := range []int{30, 240, 14400, 172800} {
		for _, mode := range []string{"early", "late", "timeout", "gap", "bad_suffix"} {
			b.Run(fmt.Sprintf("%d/%s", n, mode), func(b *testing.B) {
				w := fp.Window{Origin: 0, End: int64(n), Step: 1, AsOf: int64(n)}
				rows := make([]fp.Observation, n)
				for i := range rows {
					at := int64(i + 1)
					rows[i] = fp.Observation{At: at, KnownAt: at, Valid: true}
				}
				want := fp.Timeout
				switch mode {
				case "early":
					rows[0].Target = true
					want = fp.TargetFirst
				case "late":
					rows[n-1].Target = true
					want = fp.TargetFirst
				case "gap":
					w.End++
					w.AsOf++
					for i := range rows {
						rows[i].At++
						rows[i].KnownAt++
					}
					want = fp.Pending
				case "bad_suffix":
					rows[0].Target = true
					rows[n-1].KnownAt = 0
				}
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					r, e := fp.Evaluate(ctx, rows, w)
					if mode == "bad_suffix" {
						if !errors.Is(e, fp.ErrTime) || r != (fp.Result{}) {
							b.Fatal(r, e)
						}
					} else if e != nil || r.Outcome != want {
						b.Fatal(r, e)
					}
				}
				b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "rows/s")
			})
		}
	}
}
