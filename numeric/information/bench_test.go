// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information_test benchmarks complete public calls, including admission,
// allocation and reduction, without timing histogram construction.
package information_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/numeric/information"
)

// BenchmarkJensenShannon measures exact equality, disjoint support and rare events.
// The three regimes expose the equality path, zero-mass path and numerical kernel
// with both dominant and small positive masses. Each call publishes its own result.
// Sizes cover a small dictionary, a medium vocabulary and large fixed dictionaries.
// Reported B/op and allocs/op include the detached trace, not fixture generation.
func BenchmarkJensenShannon(b *testing.B) {
	const dominantCount = 1 << 40
	for _, n := range []int{10, 256, 4096, 65536} {
		for _, profile := range []string{"equal", "disjoint", "rare"} {
			b.Run(fmt.Sprintf("%d/%s", n, profile), func(b *testing.B) {
				left, right := make([]uint64, n), make([]uint64, n)
				for i := range left {
					switch profile {
					case "equal":
						// Different totals but exactly equal normalized distributions.
						left[i], right[i] = 1, 2
					case "disjoint":
						// Balanced, mutually exclusive supports avoid any logarithm of zero.
						if i%2 == 0 {
							left[i] = 1
						} else {
							right[i] = 1
						}
					case "rare":
						left[i], right[i] = 1, 2
					}
				}
				if profile == "rare" {
					// One dominant bin creates close normalized shares beside rare bins.
					left[0], right[0] = dominantCount, dominantCount
				}
				ctx := context.Background()
				// Validate the fixture once before starting the measurement.
				if _, err := information.JensenShannon(ctx, left, right, n); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := information.JensenShannon(ctx, left, right, n); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
