// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Benchmarks isolate the full admitted one-step pipeline, including full R.
package kalman_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/econometrics/kalman"
)

// BenchmarkStep compares all, alternating-half and missing observation masks
// at four actual rectangular shapes. The same immutable parent is reused to
// measure one transition without changing its numerical workload across b.N.
func BenchmarkStep(b *testing.B) {
	ctx := context.Background()
	for _, shape := range [][2]int{{1, 1}, {6, 3}, {32, 16}, {64, 32}} {
		d, p := shape[0], shape[1]
		for _, mode := range []string{"all", "half", "none"} {
			b.Run(fmt.Sprintf("%dx%d/%s", d, p, mode), func(b *testing.B) {
				s := start(b, 0, make([]float64, d), diagonal(d, 1))
				f := denseFrame(1, d, p, p)
				for i := range f.Valid {
					switch mode {
					case "half":
						f.Valid[i] = i%2 == 0
					case "none":
						f.Valid[i] = false
					}
				}
				// Verify setup and the actual admitted channel count before the timer.
				r, err := kalman.Step(ctx, s, f)
				if err != nil {
					b.Fatal(err)
				}
				count := 0
				for _, v := range f.Valid {
					if v {
						count++
					}
				}
				if len(r.Observed) != count {
					b.Fatal("benchmark mask changed")
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err = kalman.Step(ctx, s, f); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
