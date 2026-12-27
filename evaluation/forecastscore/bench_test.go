// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test benchmarks admitted dense and sparse paired workloads.
// Input generation is outside the timer; allocations include all published artifacts.
// AI-Hints: compare identical mask, probability and bin regimes; B/op is traffic, not peak heap.
package forecastscore_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// BenchmarkScoreBinary measures the full public scoring operation across distinct workloads.
// The timed region includes both validation passes, exact arithmetic and detached publication.
//
// What:
//   - Measure dense/sparse masks, ordinary/subnormal probability encodings, three bin counts
//     and two row counts.
//
// Why:
//   - Expose the difference between row-driven work and per-occupied-bin rational publication
//     costs.
//
// Implementation:
//   - Stage 1: Construct the fixture outside the timer with independently masked reference
//     predictions.
//   - Stage 2: Verify the expected paired count using the public facade before resetting the
//     timer.
//   - Stage 3: Measure complete ScoreBinary calls and their allocation traffic.
//
// Behavior highlights:
//   - The subnormal fixture includes positive events, so its residuals are not all small.
//   - Every operation includes output allocation; setup is deliberately excluded.
//
// Inputs:
//   - b: benchmark runner; deterministic 1,000/100,000-row inputs, 1/10/1024 bins and 100%/10%
//     common masks.
//
// Returns:
//   - Benchmark latency and allocation measurements; unexpected errors fail the run.
//
// Errors:
//   - No errors are expected for the admitted fixtures.
//
// Determinism:
//   - Fixed fixture generation and case names; timing values depend on the machine.
//
// Complexity:
//   - Each timed operation has O(n+b) fixed-width time, O(b*W) private bits and O(n+b) output.
//
// Notes:
//   - B/op measures allocation traffic, not peak memory or retained heap.
//
// AI-Hints:
//   - Do not include fixture construction or the precheck in the timed region; do not compare
//     different mask regimes as identical workloads.
func BenchmarkScoreBinary(b *testing.B) {
	// Explicit fixed fixture policies; these are not scoring defaults.
	const shortRows, longRows = 1000, 100000
	const probabilityCycle, referenceStride, eventStride, sparseStride = 1024, 7, 7, 10
	const moderateBins = 10
	// Enumerate the complete cross-product of row counts, bins, masks and encodings.
	for _, n := range []int{shortRows, longRows} {
		for _, bins := range []int{1, moderateBins, forecastscore.MaxBins} {
			for _, sparse := range []bool{false, true} {
				for _, subnormal := range []bool{false, true} {
					b.Run(fmt.Sprintf("n=%d/bins=%d/sparse=%t/subnormal=%t", n, bins, sparse, subnormal), func(b *testing.B) {
						// Allocate and populate the deterministic fixture outside the measured region.
						rows := make([]forecastscore.BinaryRow, n)
						for i := range rows {
							// Ordinary dyadic probabilities fill the fine bins without decimal drift.
							p, q := float64(i%probabilityCycle)/probabilityCycle, float64((i*referenceStride)%probabilityCycle)/probabilityCycle
							if subnormal {
								// Positive minimum-grid multiples exercise subnormal inputs independently of the event.
								p = math.Float64frombits(uint64(i%probabilityCycle + 1))
								q = math.Float64frombits(uint64((i*referenceStride)%probabilityCycle + 1))
							}
							r := fullRow(p, q, i%eventStride == 0)
							// Keep only every tenth reference available in the sparse regime.
							if sparse && i%sparseStride != 0 {
								r.BaselineValid = false
								r.Baseline = math.NaN()
							}
							rows[i] = r
						}
						ctx := context.Background()
						want := n
						if sparse {
							want = n / sparseStride
						}
						// Fail early if fixture preparation did not create the intended common cohort.
						check, err := forecastscore.ScoreBinary(ctx, rows, bins)
						if err != nil || check.Paired != want {
							b.Fatalf("setup: paired=%d err=%v", check.Paired, err)
						}
						// Exclude fixture generation and the precheck; include each detached result.
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							if _, err := forecastscore.ScoreBinary(ctx, rows, bins); err != nil {
								b.Fatal(err)
							}
						}
					})
				}
			}
		}
	}
}

// BenchmarkScoreBinaryLateValidationError isolates validation of a late malformed available probability.
// The invalid row lacks an available label but still must be rejected before result allocation.
//
// What:
//   - Measure traversal of the complete prefix preceding a final nonfinite available candidate.
//
// Why:
//   - Detect accidental result allocation or premature mask filtering on the validation-error
//     path.
//
// Implementation:
//   - Stage 1: Build a legal fixture and corrupt only the last available candidate; clear its
//     target flag.
//   - Stage 2: Construct context outside the timed region and report allocation traffic.
//   - Stage 3: Call the public facade repeatedly and classify the expected sentinel through
//     errors.Is.
//
// Behavior highlights:
//   - No common-cohort scoring or histogram allocation occurs on this error path.
//
// Inputs:
//   - b: benchmark runner; fixed lengths 1,000 and 100,000 and ten bins.
//
// Returns:
//   - Latency and allocations for the late preflight error; any unexpected error class fails
//     the run.
//
// Errors:
//   - ErrNaNInf is expected at the final row despite its absent label.
//
// Determinism:
//   - The malformed field and its original index are fixed; only timings vary.
//
// Complexity:
//   - Each operation performs O(n) validation work and O(1) auxiliary storage excluding the
//     small wrapped error.
//
// Notes:
//   - The benchmark does not manufacture an oversized slice or exercise system OOM.
//
// AI-Hints:
//   - Do not skip the final validation merely because EventValid is false.
func BenchmarkScoreBinaryLateValidationError(b *testing.B) {
	const shortRows, longRows, bins = 1000, 100000, 10
	for _, n := range []int{shortRows, longRows} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			rows := make([]forecastscore.BinaryRow, n)
			for i := range rows {
				rows[i] = fullRow(.25, .125, false)
			}
			// The last candidate remains available even though its label is not mature.
			rows[n-1].Model = math.NaN()
			rows[n-1].EventValid = false
			ctx := context.Background()
			// Precheck the sentinel and the absence of partial result storage outside timing.
			check, err := forecastscore.ScoreBinary(ctx, rows, bins)
			if !errors.Is(err, forecastscore.ErrNaNInf) || check.Included != nil || check.Model.Bins != nil || check.Baseline.Bins != nil {
				b.Fatalf("late validation fixture: result=%+v err=%v", check, err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := forecastscore.ScoreBinary(ctx, rows, bins); !errors.Is(err, forecastscore.ErrNaNInf) {
					b.Fatal(err)
				}
			}
		})
	}
}
