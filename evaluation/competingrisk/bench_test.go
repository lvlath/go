// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package competingrisk_test

import (
	"context"
	"fmt"
	cr "github.com/lvlath/go/evaluation/competingrisk"
	"testing"
)

func BenchmarkEstimate(b *testing.B) {
	for _, n := range []int{1000, 100000, 1000000} {
		for _, m := range []int{1, 30, n} {
			b.Run(fmt.Sprintf("n=%d/m=%d", n, m), func(b *testing.B) {
				r := make([]cr.Subject, n)
				for i := range r {
					r[i] = row(int64((n-1-i)%m), cr.Cause(i%3+1))
				}
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := cr.Estimate(ctx, r, n); e != nil {
						b.Fatal(e)
					}
				}
			})
		}
	}
}
