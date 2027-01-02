// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package shortfall_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/lvlath/go/execution/shortfall"
)

var benchResult *shortfall.Result

func BenchmarkMeasure(b *testing.B) {
	for _, n := range []int{1, 256, 65536} {
		for _, half := range []bool{false, true} {
			b.Run(fmt.Sprintf("n=%d/half=%t", n, half), func(b *testing.B) {
				o, f, x := ledger(n, half)
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					r, e := shortfall.Measure(ctx, o, f, x)
					if e != nil {
						b.Fatal(e)
					}
					benchResult = r
				}
			})
		}
	}
}
func BenchmarkMeasureRejectLast(b *testing.B) {
	o, f, x := ledger(65536, true)
	f[len(f)-1].Sequence = 0
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r, e := shortfall.Measure(ctx, o, f, x)
		if r != nil || !errors.Is(e, shortfall.ErrSequence) {
			b.Fatal("unexpected admission", e)
		}
	}
}
