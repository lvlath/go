// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package impact_test

import (
	"context"
	"fmt"
	"github.com/lvlath/go/market/impact"
	"testing"
)

func BenchmarkMeasure(b *testing.B) {
	for mode, name := range []string{"matched", "half_missing", "missing"} {
		for _, n := range []int{16, 1024, 65536} {
			b.Run(fmt.Sprintf("%s/%d", name, n), func(b *testing.B) {
				o, f, p := many(n, mode)
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := impact.Measure(ctx, o, f, p); e != nil {
						b.Fatal(e)
					}
				}
			})
		}
	}
}
