// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test measures the public training, preparation prefix and inference boundaries.
// Fixtures are deterministic and the measured operation never includes data generation.
package gbdt_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/lvlath/go/ml/gbdt"
)

// BenchmarkGBDT measures actual public Fit and Predict, plus the admission and
// bin preparation prefix stopped by context cancellation. Prefix includes validation;
// no test-only production export or duplicate implementation is introduced.
// PreparePrefix includes context construction/cancellation and validation, not just sorting.
// Fit includes all rounds and publication; PredictOne includes validation and output allocation.
func BenchmarkGBDT(b *testing.B) {
	for _, shape := range [][2]int{{1000, 8}, {10000, 32}, {50000, 48}} {
		for _, bins := range []int{32, 128} {
			d := fixture(shape[0], shape[1])
			p := gbdt.Plan{Rounds: 32, Depth: 3, Bins: bins, MinLeaf: 8, LearnRate: 0.2, Lambda: 1, MaxCells: d.Rows * d.Cols, MaxNodes: 32 * 15}
			name := fmt.Sprintf("%dx%d/B%d", d.Rows, d.Cols, bins)
			b.Run(name+"/PreparePrefix", func(b *testing.B) {
				// The deterministic stop follows all admission, copying, sorting and encoding.
				// Keep this calculation synchronized with the public cancellation regression.
				stop := preparationCheckpoint(d)
				c := newCountContext(stop)
				r, e := gbdt.Fit(c, d, p)
				c.cancel()
				if r != nil || !errors.Is(e, context.Canceled) || c.calls != stop {
					b.Fatalf("prefix checkpoint: %v", e)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					c := newCountContext(stop)
					r, e := gbdt.Fit(c, d, p)
					c.cancel()
					if r != nil || !errors.Is(e, context.Canceled) {
						b.Fatal(e)
					}
				}
			})
			b.Run(name+"/Fit", func(b *testing.B) {
				fitOK(b, d, p)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := gbdt.Fit(context.Background(), d, p); e != nil {
						b.Fatal(e)
					}
				}
			})
			b.Run(name+"/PredictOne", func(b *testing.B) {
				r := fitOK(b, d, p)
				row := d.X[:d.Cols]
				predictOK(b, r.Model, row, 1)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, e := gbdt.Predict(context.Background(), r.Model, row, 1); e != nil {
						b.Fatal(e)
					}
				}
			})
		}
	}
}
