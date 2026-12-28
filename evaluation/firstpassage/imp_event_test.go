// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage_test

import (
	fp "github.com/lvlath/go/evaluation/firstpassage"
	"testing"
)

func TestAcceptance(t *testing.T) {
	cases := []struct {
		word []int
		late bool
		want fp.Result
	}{
		{[]int{0, 1, 2}, true, fp.Result{Outcome: fp.TargetFirst, Index: 1, At: 120, KnownAt: 145, Confirmed: 2, LabelValid: true, TargetWon: true}},
		{[]int{2, 1, 4}, false, fp.Result{Outcome: fp.StopFirst, Index: 0, At: 110, KnownAt: 110, Confirmed: 1, LabelValid: true}},
		{[]int{0, 0, 1}, false, fp.Result{Outcome: fp.TargetFirst, Index: 2, At: 130, KnownAt: 130, Confirmed: 3, LabelValid: true, TargetWon: true}},
		{[]int{0, 3, 0}, false, fp.Result{Outcome: fp.Ambiguous, Index: 1, At: 120, KnownAt: 120, Confirmed: 2}},
		{[]int{0, 4, 1}, false, fp.Result{Outcome: fp.Censored, Index: 1, At: 120, KnownAt: 120, Confirmed: 1}},
		{[]int{0, 5, 1}, false, fp.Result{Outcome: fp.Pending, Index: -1, At: 120, KnownAt: 110, Confirmed: 1}},
		{[]int{0, 0, 0}, false, fp.Result{Outcome: fp.Timeout, Index: 2, At: 130, KnownAt: 130, Confirmed: 3, LabelValid: true}},
		{[]int{5, 5, 5}, false, fp.Result{Outcome: fp.Pending, Index: -1, At: 110, KnownAt: 100}},
	}
	for _, c := range cases {
		rows, w := fixture(c.word, c.late)
		w.AsOf = 150
		if got := evaluate(t, rows, w); got != c.want {
			t.Fatalf("%v: %+v != %+v", c.word, got, c.want)
		}
	}
}

func TestExhaustive(t *testing.T) {
	for n, power := 1, 6; n <= 5; n, power = n+1, power*6 {
		for code := 0; code < power; code++ {
			word := make([]int, n)
			x := code
			for i := range word {
				word[i] = x % 6
				x /= 6
			}
			for _, late := range []bool{false, true} {
				rows, w := fixture(word, late)
				got := evaluate(t, rows, w)
				if want := oracle(rows, w); got != want {
					t.Fatalf("%v late=%v: %+v != %+v", word, late, got, want)
				}
				for i := range rows {
					rows[i].Target, rows[i].Stop = rows[i].Stop, rows[i].Target
				}
				swapped := evaluate(t, rows, w)
				want := got
				switch got.Outcome {
				case fp.TargetFirst:
					want.Outcome = fp.StopFirst
					want.TargetWon = false
				case fp.StopFirst:
					want.Outcome = fp.TargetFirst
					want.TargetWon = true
				}
				if swapped != want {
					t.Fatalf("swap %v: %+v != %+v", word, swapped, want)
				}
			}
		}
	}
}

func TestRevisionSuffixShift(t *testing.T) {
	rows, w := fixture([]int{0, 5, 1}, true)
	before := evaluate(t, rows, w)
	if before.Outcome != fp.Pending {
		t.Fatal(before)
	}
	rows, w = fixture([]int{0, 0, 1}, true)
	after := evaluate(t, rows, w)
	if after.Outcome != fp.TargetFirst || after.KnownAt != 145 {
		t.Fatal(after)
	}
	rows, w = fixture([]int{0, 1, 2}, true)
	r := evaluate(t, rows, w)
	rows[2].KnownAt = 200
	rows[2].Stop = false
	if evaluate(t, rows, w) != r {
		t.Fatal("suffix changed witness")
	}
	for i := range rows {
		rows[i].At -= 150
		rows[i].KnownAt -= 150
	}
	w.Origin -= 150
	w.End -= 150
	w.AsOf -= 150
	r.At -= 150
	r.KnownAt -= 150
	if evaluate(t, rows, w) != r {
		t.Fatal("shift changed outcome")
	}
}
