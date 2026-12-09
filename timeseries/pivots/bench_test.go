// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package pivots_test

import (
	"context"
	"fmt"
	"math/rand"
	"testing"

	"github.com/lvlath/go/timeseries/pivots"
)

// BenchmarkDetect compares dominance pruning, plateau multiplicities and random
// event output with the same 100000-observation input shape.
func BenchmarkDetect(b *testing.B) {
	const n = 100_000
	for _, shape := range []string{"monotone", "plateau", "random"} {
		x := make([]float64, n)
		rng := rand.New(rand.NewSource(43))
		for i := range x {
			switch shape {
			case "monotone":
				x[i] = float64(i)
			case "plateau":
				x[i] = 42
			case "random":
				x[i] = rng.Float64()
			}
		}
		for _, width := range []int{5, 129} {
			opts := pivots.Options{Left: width / 2, Right: width / 2}
			b.Run(fmt.Sprintf("%s/W=%d", shape, width), func(b *testing.B) {
				ctx := context.Background()
				b.ReportAllocs()
				b.SetBytes(n * 8)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := pivots.DetectResult(ctx, x, nil, opts); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkStreamPush isolates warmed, tie-heavy, event-free updates.
func BenchmarkStreamPush(b *testing.B) {
	for _, width := range []int{5, 129} {
		b.Run(fmt.Sprintf("plateau/W=%d", width), func(b *testing.B) {
			s, err := pivots.New(pivots.Options{Left: width / 2, Right: width / 2})
			if err != nil {
				b.Fatal(err)
			}
			for i := 0; i < width; i++ {
				if _, _, err := s.Push(42, true); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, ok, err := s.Push(42, true); err != nil || ok {
					b.Fatalf("unexpected event=%t error=%v", ok, err)
				}
			}
		})
	}
}

// BenchmarkDetectOversizedWindow measures the mandatory validation-only path.
// The configured width is approximately two billion observations, but n is five.
// Any period-sized allocation would make this benchmark operationally unusable.
func BenchmarkDetectOversizedWindow(b *testing.B) {
	const shoulder = 1_000_000_000
	x := []float64{1, 2, 3, 2, 1}
	opts := pivots.Options{Left: shoulder, Right: shoulder}
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		events, err := pivots.Detect(ctx, x, nil, opts)
		if err != nil || len(events) != 0 {
			b.Fatalf("unexpected oversized result: %v, %v", events, err)
		}
	}
}

// BenchmarkStreamPushConfirmed measures the warmed event-rich regime separately
// from plateau counting: W=3 and alternating finite observations emit on every step.
func BenchmarkStreamPushConfirmed(b *testing.B) {
	stream, err := pivots.NewSymmetric(1)
	if err != nil {
		b.Fatal(err)
	}
	// Warm both queues to their maximum required capacities before timing.
	for _, value := range []float64{0, 1, 0, 1, 0, 1} {
		if _, _, err := stream.Push(value, true); err != nil {
			b.Fatal(err)
		}
	}
	var next float64
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, ok, err := stream.Push(next, true)
		if err != nil || !ok {
			b.Fatalf("expected one event: ok=%t err=%v", ok, err)
		}
		next = 1 - next
	}
}
