// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage_test

import (
	"context"
	"fmt"
	fp "github.com/lvlath/go/evaluation/firstpassage"
)

// ExampleEvaluate_equipment tracks recovery and emergency vibration thresholds.
func ExampleEvaluate_equipment() {
	temperatures := []int{94, 93, 92, 91, 90, 89, 88, 85, 81, 79, 77, 76}
	vibration := []int{4, 4, 5, 5, 5, 4, 4, 3, 3, 3, 2, 2}
	rows, w := fixture(make([]int, len(temperatures)), false)
	w.AsOf = w.End
	for i := range rows {
		rows[i].Target = temperatures[i] <= 80
		rows[i].Stop = vibration[i] >= 8
	}
	r, e := fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.TargetFirst, r.At, r.Confirmed)
	// Output:
	// <nil> true 200 10
}

// ExampleEvaluate_ambiguity preserves both boundary hits in an interval.
func ExampleEvaluate_ambiguity() {
	highs := []int{101, 102, 101, 103, 104, 108, 105, 104, 103, 102, 101, 100}
	lows := []int{99, 98, 99, 98, 97, 92, 98, 99, 99, 98, 97, 98}
	rows, w := fixture(make([]int, len(highs)), false)
	w.AsOf = w.End
	for i := range rows {
		rows[i].Target = highs[i] >= 107
		rows[i].Stop = lows[i] <= 93
	}
	r, e := fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.Ambiguous, r.LabelValid, r.Confirmed)
	// Output:
	// <nil> true false 6
}

// ExampleEvaluate_loss compares a finalized sensor loss against an absent message.
func ExampleEvaluate_loss() {
	word := []int{0, 0, 0, 4, 0, 1, 0, 0, 0, 0, 0, 0}
	rows, w := fixture(word, false)
	w.AsOf = w.End
	r, e := fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.Censored, r.Confirmed, r.KnownAt)
	word[3] = 5
	rows, w = fixture(word, false)
	w.AsOf = w.End
	r, e = fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.Pending, r.Confirmed, r.KnownAt)
	// Output:
	// <nil> true 3 140
	// <nil> true 3 130
}

// ExampleEvaluate_revision demonstrates late telemetry without backdating a label.
func ExampleEvaluate_revision() {
	word := []int{5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	rows, w := fixture(word, false)
	w.AsOf = w.End
	r, e := fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.Pending, r.KnownAt)
	word[0] = 0
	rows, w = fixture(word, true)
	w.AsOf = w.End
	r, e = fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.TargetFirst, r.At, r.KnownAt)
	// Output:
	// <nil> true 100
	// <nil> true 120 145
}

// ExampleEvaluate_timeout distinguishes a complete inspection from a missing observation.
func ExampleEvaluate_timeout() {
	pressure := []int{101, 102, 103, 104, 105, 104, 103, 102, 101, 100, 99, 98}
	rows, w := fixture(make([]int, len(pressure)), false)
	w.AsOf = w.End
	for i := range rows {
		rows[i].Target = pressure[i] >= 110
		rows[i].Stop = pressure[i] <= 90
	}
	r, e := fp.Evaluate(context.Background(), rows, w)
	fmt.Println(e, r.Outcome == fp.Timeout, r.LabelValid, r.TargetWon, r.Confirmed)
	// Output:
	// <nil> true true false 12
}
