// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public chronological detector contract.
// Fixtures and checks are self-contained; no internal test exports or reflection are used.

package cusum_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/timeseries/cusum"
)

const benchmarkRows = 1_000_000

// BenchmarkDetectMillion measures one million admitted rows in silent, event-dense, and exact-normalization regimes.
func BenchmarkDetectMillion(b *testing.B) {
	for _, c := range []struct {
		name  string
		o     cusum.Options
		value func(int) float64
	}{
		{"ordinary", goldenOptions(), func(i int) float64 { return float64(i%9-4) / 4 }},
		{"frequent", cusum.Options{Scale: 1, Threshold: 1}, func(i int) float64 { return float64(1 - 2*(i%2)) }},
		{"complexScale", cusum.Options{Center: -math.MaxFloat64, Scale: math.MaxFloat64, Allowance: .1, Threshold: 4}, func(i int) float64 { return math.MaxFloat64 / float64(i%5+1) }},
	} {
		b.Run(c.name, func(b *testing.B) {
			x := make([]float64, benchmarkRows)
			for i := range x {
				x[i] = c.value(i)
			}
			ctx := context.Background()
			b.ReportAllocs()
			b.SetBytes(8 * benchmarkRows)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := cusum.Detect(ctx, x, nil, c.o); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkStreamPush measures steady-state single-slot cost and heap allocations for ordinary, wide, and gap paths.
func BenchmarkStreamPush(b *testing.B) {
	for _, c := range []struct {
		name  string
		o     cusum.Options
		x     float64
		valid bool
	}{{"ordinary", goldenOptions(), 1.25, true}, {"wide", cusum.Options{Center: -math.MaxFloat64, Scale: math.MaxFloat64, Threshold: 2}, math.MaxFloat64, true}, {"gap", goldenOptions(), math.NaN(), false}} {
		b.Run(c.name, func(b *testing.B) {
			s := newStream(b, c.o)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, _, err := s.Push(c.x, c.valid); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkStructuredBatchMillion compares the event-only facade's quiet path
// with the structured result and atomic ingestion of an equally sized quiet chunk.
// Input preparation, stream construction and timer setup are outside measured loops.
func BenchmarkStructuredBatchMillion(b *testing.B) {
	x := make([]float64, benchmarkRows)
	for i := range x {
		x[i] = float64(i%9-4) / 4
	}
	o := goldenOptions()
	ctx := context.Background()
	b.Run("analyze", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(8 * benchmarkRows)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := cusum.Analyze(ctx, x, nil, o); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("pushBatch", func(b *testing.B) {
		s := newStream(b, o)
		b.ReportAllocs()
		b.SetBytes(8 * benchmarkRows)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := s.PushBatch(ctx, x, nil); err != nil {
				b.Fatal(err)
			}
		}
	})
}
