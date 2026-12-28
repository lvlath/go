// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage_test exercises only the public episode-labeling contract.
// Test data and independent witnesses do not use private production helpers.
package firstpassage_test

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/firstpassage"
)

// TestAcceptance anchors the eight hand-computed results, including all fields.
// The dense oracle is not used to construct these expected values.
func TestAcceptance(t *testing.T) {
	cases := []struct {
		word []int
		late bool
		want firstpassage.Result
	}{
		{[]int{0, 1, 2}, true, firstpassage.Result{Outcome: firstpassage.TargetFirst, Index: 1, At: 120, KnownAt: 145, Confirmed: 2, LabelValid: true, TargetWon: true}},
		{[]int{2, 1, 4}, false, firstpassage.Result{Outcome: firstpassage.StopFirst, Index: 0, At: 110, KnownAt: 110, Confirmed: 1, LabelValid: true}},
		{[]int{0, 0, 1}, false, firstpassage.Result{Outcome: firstpassage.TargetFirst, Index: 2, At: 130, KnownAt: 130, Confirmed: 3, LabelValid: true, TargetWon: true}},
		{[]int{0, 3, 0}, false, firstpassage.Result{Outcome: firstpassage.Ambiguous, Index: 1, At: 120, KnownAt: 120, Confirmed: 2}},
		{[]int{0, 4, 1}, false, firstpassage.Result{Outcome: firstpassage.Censored, Index: 1, At: 120, KnownAt: 120, Confirmed: 1}},
		{[]int{0, 5, 1}, false, firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: 120, KnownAt: 110, Confirmed: 1}},
		{[]int{0, 0, 0}, false, firstpassage.Result{Outcome: firstpassage.Timeout, Index: 2, At: 130, KnownAt: 130, Confirmed: 3, LabelValid: true}},
		{[]int{5, 5, 5}, false, firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: 110, KnownAt: 100}},
	}
	for _, c := range cases {
		rows, w := fixture(c.word, c.late)
		w.AsOf = 150
		if got := evaluate(t, rows, w); got != c.want {
			t.Fatalf("%v: %+v != %+v", c.word, got, c.want)
		}
	}
}

// TestExhaustive checks every word of six states through five ticks, with and without delay.
// Role swapping is independent of the dense oracle and must preserve uncertainty.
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
				case firstpassage.TargetFirst:
					want.Outcome = firstpassage.StopFirst
					want.TargetWon = false
				case firstpassage.StopFirst:
					want.Outcome = firstpassage.TargetFirst
					want.TargetWon = true
				case firstpassage.Timeout, firstpassage.Ambiguous, firstpassage.Censored, firstpassage.Pending:
					// These outcomes do not designate a winning event; preserve the full result.
				default:
					t.Fatalf("unexpected successful outcome: %d", got.Outcome)
				}
				if swapped != want {
					t.Fatalf("swap %v: %+v != %+v", word, swapped, want)
				}
			}
		}
	}
}

// TestRevisionSuffixShift verifies immutable revisions, suffix isolation and time translation.
// Translating all time coordinates by one constant cannot change event classification.
func TestRevisionSuffixShift(t *testing.T) {
	rows, w := fixture([]int{0, 5, 1}, true)
	before := evaluate(t, rows, w)
	if before.Outcome != firstpassage.Pending {
		t.Fatal(before)
	}
	rows, w = fixture([]int{0, 0, 1}, true)
	after := evaluate(t, rows, w)
	if after.Outcome != firstpassage.TargetFirst || after.KnownAt != 145 {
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

// TestResultProjections distinguishes structural nilness from unknown and known labels.
// A zero time remains a valid maturity time; invalid payloads never escape their mask.
func TestResultProjections(t *testing.T) {
	var nilResult *firstpassage.Result
	var nilable interface{ IsNil() bool } = nilResult
	if !nilable.IsNil() || (&firstpassage.Result{}).IsNil() {
		t.Fatal("nilability must depend only on pointer identity")
	}
	if won, knownAt, valid := nilResult.BinaryLabel(); won || knownAt != 0 || valid {
		t.Fatal("nil receiver exposed a binary label")
	}
	for _, word := range [][]int{{1}, {2}, {0}, {3}, {4}, {5}} {
		rows, w := fixture(word, false)
		// Move the decisive time to zero; a true mask must preserve that coordinate.
		w.Origin, w.End, w.AsOf = -10, 0, 0
		for i := range rows {
			rows[i].At, rows[i].KnownAt = 0, 0
		}
		r := evaluate(t, rows, w)
		if r.IsNil() {
			t.Fatal("successful result is not nil")
		}
		won, knownAt, valid := r.BinaryLabel()
		if won != (word[0] == 1) || knownAt != 0 || valid != (word[0] <= 2) {
			t.Fatalf("state %v: projection=(%v,%d,%v) result=%+v", word, won, knownAt, valid, r)
		}
	}
	// Masked payloads are ignored, even if the caller accidentally retains diagnostic values.
	masked := firstpassage.Result{KnownAt: 145, TargetWon: true}
	if won, knownAt, valid := masked.BinaryLabel(); won || knownAt != 0 || valid {
		t.Fatal("false mask exposed payload")
	}
	zero := firstpassage.Result{}
	if won, knownAt, valid := zero.BinaryLabel(); won || knownAt != 0 || valid {
		t.Fatal("zero result exposed payload")
	}
}

// TestEvaluateAt compares the wrapper to canonical Evaluate on every outcome and error.
// The caller's risk window and observation slice must remain unchanged across revisions.
func TestEvaluateAt(t *testing.T) {
	ctx := context.Background()
	for _, word := range [][]int{{1}, {2}, {0}, {3}, {4}, {5}} {
		rows, w := fixture(word, true)
		original := w
		for _, cutoff := range []int64{99, 100, 144, 145, 200} {
			canonical := w
			canonical.AsOf = cutoff
			want, wantErr := firstpassage.Evaluate(ctx, rows, canonical)
			got, gotErr := firstpassage.EvaluateAt(ctx, rows, w, cutoff)
			// Distinct wrappers are not pointer-identical; compare their underlying sentinel.
			wantCause := wantErr
			if cause := errors.Unwrap(wantErr); cause != nil {
				wantCause = cause
			}
			if got != want || !errors.Is(gotErr, wantCause) || w != original {
				t.Fatalf("cutoff %d: got %+v, %v; want %+v, %v; window %+v", cutoff, got, gotErr, want, wantErr, w)
			}
		}
	}
	// An explicit cutoff does not weaken nil-context or cancellation priority.
	if r, err := firstpassage.EvaluateAt(nil, nil, firstpassage.Window{}, 0); r != (firstpassage.Result{}) || !errors.Is(err, firstpassage.ErrNilContext) {
		t.Fatalf("nil context: %+v, %v", r, err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if r, err := firstpassage.EvaluateAt(cancelled, nil, firstpassage.Window{}, 0); r != (firstpassage.Result{}) || !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %+v, %v", r, err)
	}
}

// TestConcurrentReadOnlyInputs verifies detached values and stable shared read-only input.
// Parallel readers must not mutate the caller's backing array or affect independent results.
func TestConcurrentReadOnlyInputs(t *testing.T) {
	rows, w := fixture([]int{0, 0, 1, 0, 2, 3, 4, 5, 0, 0, 0, 0}, true)
	original := slices.Clone(rows)
	want := oracle(rows, w)
	for _, name := range []string{"readerA", "readerB", "readerC", "readerD"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			for i := 0; i < 64; i++ {
				got := evaluate(t, rows, w)
				if got != want || !slices.Equal(rows, original) {
					t.Fatalf("result or input changed: %+v", got)
				}
				// Editing one returned value cannot affect any subsequent call.
				got.TargetWon = !got.TargetWon
				if next := evaluate(t, rows, w); next != want || got == next {
					t.Fatal("result mutation affected independent evaluation")
				}
			}
		})
	}
}

// TestLateLossAndGap verifies which availability timestamps belong to the evidence prefix.
// An explicit loss participates in proof time; a later row after an absent tick never does.
func TestLateLossAndGap(t *testing.T) {
	rows, w := fixture([]int{0, 4, 1}, true)
	rows[1].KnownAt = 160
	rows[2].KnownAt = 200
	want := firstpassage.Result{Outcome: firstpassage.Censored, Index: 1, At: 120, KnownAt: 160, Confirmed: 1}
	if got := evaluate(t, rows, w); got != want {
		t.Fatalf("loss: %+v != %+v", got, want)
	}
	rows = append(rows[:1:1], rows[2])
	want = firstpassage.Result{Outcome: firstpassage.Pending, Index: -1, At: 120, KnownAt: 145, Confirmed: 1}
	if got := evaluate(t, rows, w); got != want {
		t.Fatalf("gap: %+v != %+v", got, want)
	}
}
