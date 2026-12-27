// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test measures complete Split admission and late validation failure.
// Fixture construction and deterministic target schedules are excluded from the timer.
package walkforward_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/lvlath/go/evaluation/walkforward"
)

// benchmarkRows builds the exact requested number of rows and ascending grouped issues.
// All valid risk endpoints fit; latePercent marks labels beyond their own period cutoff.
// Complexity: O(n) time and O(n) storage outside the measured operation.
func benchmarkRows(n, group, latePercent int) ([]walkforward.Observation, walkforward.Window) {
	// The final group can be partial; ceiling division is safe for these bounded fixtures.
	groups := int64((n + group - 1) / group)
	w := walkforward.Window{Start: 0, TrainEnd: groups / 3, CalibrationStart: groups / 3, CalibrationEnd: 2 * groups / 3, TestStart: 2 * groups / 3, TestEnd: groups, MaxRows: n}
	rows := make([]walkforward.Observation, n)
	for i := range rows {
		issue := int64(i / group)
		row := readyRow(issue, uint64(i%group), issue+1, issue+1)
		// One in every five rows has a late label in the 20% regime, without changing issuance.
		if latePercent == 20 && i%5 == 0 {
			switch {
			case issue < w.TrainEnd:
				row.LabelAt = w.TrainEnd + 1
			case issue < w.CalibrationEnd:
				row.LabelAt = w.CalibrationEnd + 1
			default:
				row.LabelAt = w.TestEnd + 1
			}
		}
		rows[i] = row
	}
	return rows, w
}

// BenchmarkSplit measures the full two-pass operation and result allocation.
// Group size separates unique issues from simultaneous instruments; late labels
// exercise the retrospective rejection path without changing the row count.
func BenchmarkSplit(b *testing.B) {
	for _, n := range []int{10_080, 1_000_000} {
		for _, group := range []int{1, 12} {
			for _, late := range []int{0, 20} {
				b.Run(fmt.Sprintf("n%d/group%d/late%d", n, group, late), func(b *testing.B) {
					// Construct and audit the fixture before starting the measured path.
					rows, w := benchmarkRows(n, group, late)
					ctx := context.Background()
					check := mustSplit(b, rows, w)
					lateCount := 0
					for _, a := range check.Rows {
						if a.Reason == walkforward.LateLabel {
							lateCount++
						} else if a.Reason != walkforward.Accepted {
							b.Fatalf("unexpected admission: %+v", a)
						}
					}
					if lateCount != n*late/100 {
						b.Fatalf("late labels: %d, expected %d", lateCount, n*late/100)
					}
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						// Measure full validation, allocation, classification and publication.
						r, err := walkforward.Split(ctx, rows, w)
						if err != nil || len(r.Rows) != n {
							b.Fatalf("Split: len=%d, err=%v", len(r.Rows), err)
						}
					}
					b.StopTimer()
					b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(n), "ns/row")
				})
			}
		}
	}
}

// BenchmarkSplitInvalidLastKey isolates full validation with no result allocation.
// Both sizes use a duplicate identity on the last row so early failure cannot shorten the scan.
func BenchmarkSplitInvalidLastKey(b *testing.B) {
	for _, n := range []int{10_080, 1_000_000} {
		b.Run(fmt.Sprintf("n%d", n), func(b *testing.B) {
			rows, w := benchmarkRows(n, 12, 0)
			rows[n-1].Issue, rows[n-1].Key = rows[n-2].Issue, rows[n-2].Key
			ctx := context.Background()
			check, err := walkforward.Split(ctx, rows, w)
			mustFail(b, check, err, walkforward.ErrOrder)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				r, e := walkforward.Split(ctx, rows, w)
				if !errors.Is(e, walkforward.ErrOrder) || r.Rows != nil || r.Window != (walkforward.Window{}) {
					b.Fatalf("expected zero result and ErrOrder, got %v", e)
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(n), "ns/row")
		})
	}
}
