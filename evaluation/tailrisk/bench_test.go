// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test measures complete empirical computations by input shape.
// This file keeps data construction outside the benchmark timer.
package tailrisk_test

import (
	"context"
	"fmt"
	"github.com/lvlath/go/evaluation/tailrisk"
	"testing"
)

func BenchmarkCompute(b *testing.B) {
	for _, n := range []int{128, 10000, 1000000} {
		for _, profile := range []string{"ascending", "descending", "equal", "outliers"} {
			for _, den := range []uint32{20, 1000} {
				b.Run(fmt.Sprintf("%d/%s/tail1-%d", n, profile, den), func(b *testing.B) {
					x := make([]int64, n)
					for i := range x {
						switch profile {
						case "ascending":
							x[i] = int64(i)
						case "descending":
							x[i] = int64(n - i)
						case "equal":
							x[i] = 17
						case "outliers":
							if i%101 == 0 {
								x[i] = 1000000
							}
						}
					}
					l := tailrisk.Level{Numerator: den - 1, Denominator: den}
					ctx := context.Background()
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						r, e := tailrisk.Compute(ctx, x, l)
						if e != nil || !r.Defined || r.N != n {
							b.Fatal(r, e)
						}
					}
				})
			}
		}
	}
}
