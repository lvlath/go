// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test verifies public exact attribution contracts.
// Independent witnesses and workload data avoid implementation-dependent assertions.
package impact_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/market/impact"
)

// BenchmarkMeasure measures the full canonical call, including validation and publication.
// Three mark-coverage regimes and three ledger extents reuse prepared input outside timing.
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
