// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal_test measures the canonical operations on reproducible score regimes.
// Fixtures are built outside the timer; no benchmark intentionally executes an error path.
package conformal_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/ml/conformal"
)

const (
	benchSmall         = 100
	benchMedium        = 10_000
	benchLarge         = 1_000_000
	benchMixPeriod     = 257
	benchMixMultiplier = 73
	benchSwapStride    = 128
)

// benchmarkScores produces either all-equal, nearly ordered or periodic mixed scores.
// All scores are exact nonnegative integer distances and every row is admitted.
// Time O(n), Space O(n); preparation is excluded from the timed operations.
func benchmarkScores(n int, regime string) []conformal.Example {
	rows := make([]conformal.Example, n)
	for i := range rows {
		v := float64(i)
		switch regime {
		case "equal":
			v = 3
		case "mixed":
			v = float64((i % benchMixPeriod) * benchMixMultiplier % benchMixPeriod)
		}
		rows[i] = conformal.Example{Target: v}
	}
	if regime == "nearly_ordered" {
		for i := 1; i < n; i += benchSwapStride {
			rows[i-1], rows[i] = rows[i], rows[i-1]
		}
	}
	return rows
}

// BenchmarkFit measures validation, score formation, private sorting and diagnostics together.
// Equal scores stress tie counting; nearly ordered scores expose sort adaptivity; mixed scores
// represent a repeated nontrivial workload. Every benchmark reports allocations.
func BenchmarkFit(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{benchSmall, benchMedium, benchLarge} {
		for _, regime := range []string{"equal", "nearly_ordered", "mixed"} {
			b.Run(fmt.Sprintf("n=%d/%s", n, regime), func(b *testing.B) {
				rows := benchmarkScores(n, regime)
				policy := conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 10}, MaxRows: n}
				probe, err := conformal.Fit(ctx, rows, policy)
				if err != nil || !probe.Finite || probe.Count != n {
					b.Fatalf("invalid setup: %v", err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := conformal.Fit(ctx, rows, policy); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkApply measures the finite output path separately from Fit, for equal,
// nearly ordered and mixed bounds, and the validation-only unavailable state.
// The model is fitted once outside the timer, and each call owns its result.
func BenchmarkApply(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{benchSmall, benchMedium, benchLarge} {
		for _, regime := range []string{"equal", "nearly_ordered", "mixed", "unavailable"} {
			b.Run(fmt.Sprintf("n=%d/%s", n, regime), func(b *testing.B) {
				// A one-row sample is enough at alpha=1/2, but not at alpha=1/10.
				alpha := conformal.Fraction{Num: 1, Den: 2}
				if regime == "unavailable" {
					alpha.Den = 10
				}
				fit, err := conformal.Fit(ctx, []conformal.Example{{Target: 0.25}}, conformal.Plan{Alpha: alpha, MaxRows: n})
				if err != nil || fit.Finite != (regime != "unavailable") {
					b.Fatalf("invalid model setup: %v", err)
				}
				preds := make([]conformal.Bounds, n)
				for i := range preds {
					v := float64(i)
					switch regime {
					case "equal":
						v = 3
					case "mixed", "unavailable":
						v = float64((i%benchMixPeriod)*benchMixMultiplier%benchMixPeriod) - 128
					}
					preds[i] = conformal.Bounds{Lower: v, Upper: v + 0.5}
				}
				if regime == "nearly_ordered" {
					for i := 1; i < n; i += benchSwapStride {
						preds[i-1], preds[i] = preds[i], preds[i-1]
					}
				}
				probe, err := conformal.Apply(ctx, fit.Model, preds)
				if err != nil || probe.Count != n || probe.Finite != fit.Finite {
					b.Fatalf("invalid prediction setup: %v", err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := conformal.Apply(ctx, fit.Model, preds); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
