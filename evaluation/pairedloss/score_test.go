// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File score_test.go anchors shape, mask, publication and cancellation contracts.
package pairedloss_test

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

func TestScoreAcceptance(t *testing.T) {
	ctx := context.Background()
	y, m, b := []float64{1, -1, 2}, []float64{.5, -.5, 9}, []float64{0, 0, 0}
	mv := []bool{true, true, false}
	got, err := pairedloss.Score(ctx, y, m, b, nil, mv, nil)
	mustOK(t, err)
	want := pairedloss.Result{Summary: pairedloss.Summary{Scheduled: 3, ActualCount: 3, ModelCount: 2, BaselineCount: 3, PairedCount: 2, Coverage: 2.0 / 3, ModelMAE: .5, BaseMAE: 1, Gain: .5, CoverageDefined: true, LossDefined: true}, RowDelta: []float64{.5, .5, 0}, Paired: []bool{true, true, false}}
	mustResult(t, got, want)
	// Output mutation must not affect a repeated call or original input buffers.
	got.RowDelta[0], got.Paired[0] = 99, false
	again, err := pairedloss.Score(ctx, y, m, b, nil, mv, nil)
	mustOK(t, err)
	mustResult(t, again, want)
	if !slices.Equal(y, []float64{1, -1, 2}) || !slices.Equal(m, []float64{.5, -.5, 9}) || !slices.Equal(b, []float64{0, 0, 0}) || !slices.Equal(mv, []bool{true, true, false}) {
		t.Fatal("inputs mutated")
	}
	// Adding an unavailable target changes scheduling and individual prediction counts only.
	rows := []pairedloss.Row{allValid(1, .5, 0), allValid(-1, -.5, 0), {Actual: 2, Model: 9, Baseline: 0, ActualValid: true, BaselineValid: true}, {Actual: math.NaN(), ModelValid: true, BaselineValid: true}}
	extra, err := pairedloss.ScoreRows(ctx, rows)
	mustOK(t, err)
	want.Scheduled++
	want.ModelCount++
	want.BaselineCount++
	want.RowDelta = append(want.RowDelta, 0)
	want.Paired = append(want.Paired, false)
	mustResult(t, extra, want)
}

func TestScoreHiddenGainAndNoPairs(t *testing.T) {
	ctx := context.Background()
	huge := math.Ldexp(1, 54)
	for _, swap := range []bool{false, true} {
		m, b := []float64{huge, 1}, []float64{huge, 2}
		sign := 1.0
		if swap {
			m, b = b, m
			sign = -1
		}
		got, err := pairedloss.Score(ctx, []float64{0, 0}, m, b, nil, nil, nil)
		mustOK(t, err)
		mustResult(t, got, pairedloss.Result{Summary: pairedloss.Summary{Scheduled: 2, ActualCount: 2, ModelCount: 2, BaselineCount: 2, PairedCount: 2, Coverage: 1, ModelMAE: huge / 2, BaseMAE: huge / 2, Gain: sign * .5, CoverageDefined: true, LossDefined: true}, RowDelta: []float64{0, sign}, Paired: []bool{true, true}})
	}
	for _, actualValid := range []bool{false, true} {
		r := pairedloss.Row{Actual: 1, ActualValid: actualValid, Model: math.NaN(), Baseline: math.Inf(1)}
		got, err := pairedloss.ScoreRows(ctx, []pairedloss.Row{r})
		mustOK(t, err)
		want := pairedloss.Summary{Scheduled: 1, CoverageDefined: actualValid}
		if actualValid {
			want.ActualCount = 1
		}
		mustResult(t, got, pairedloss.Result{Summary: want, RowDelta: []float64{0}, Paired: []bool{false}})
	}
}

func TestScoreExtremePublication(t *testing.T) {
	ctx := context.Background()
	maxF := math.MaxFloat64
	rows := []pairedloss.Row{allValid(-maxF, maxF, maxF), allValid(0, 0, 0)}
	got, err := scoreColumns(ctx, rows)
	mustOK(t, err)
	mustResult(t, got, pairedloss.Result{Summary: pairedloss.Summary{Scheduled: 2, ActualCount: 2, ModelCount: 2, BaselineCount: 2, PairedCount: 2, Coverage: 1, ModelMAE: maxF, BaseMAE: maxF, CoverageDefined: true, LossDefined: true}, RowDelta: []float64{0, 0}, Paired: []bool{true, true}})
	rows[0].Baseline = -maxF
	for _, swap := range []bool{false, true} {
		a := fold(t, rows)
		s, err := a.Summary()
		mustOK(t, err)
		want := pairedloss.Summary{Scheduled: 2, ActualCount: 2, ModelCount: 2, BaselineCount: 2, PairedCount: 2, Coverage: 1, ModelMAE: maxF, Gain: -maxF, CoverageDefined: true, LossDefined: true}
		if swap {
			want.ModelMAE, want.BaseMAE, want.Gain = 0, maxF, maxF
		}
		mustSummary(t, s, want)
		got, err := scoreColumns(ctx, rows)
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustResult(t, got, pairedloss.Result{})
		single := fold(t, rows[:1])
		s, err = single.Summary()
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustSummary(t, s, pairedloss.Summary{})
		// Equal wide losses have finite zero delta, but the summary itself overflows.
		got, err = pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(-maxF, maxF, maxF)})
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustResult(t, got, pairedloss.Result{})
		rows[0].Model, rows[0].Baseline = rows[0].Baseline, rows[0].Model
	}
	// Rounded representability, not strict exact range: max+small rounds to max.
	got, err = pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(-1, maxF, -1)})
	mustOK(t, err)
	mustFloat(t, got.ModelMAE, maxF, "rounded finite max")
	mustFloat(t, got.Gain, -maxF, "rounded finite negative max")
	// Exactly halfway to infinity rounds up to the even next binade, hence ErrRange.
	halfULP := math.Ldexp(1, 970)
	got, err = pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(-halfULP, maxF, -halfULP)})
	mustErrorIs(t, err, pairedloss.ErrRange)
	mustResult(t, got, pairedloss.Result{})
}

func TestScoreTiesAndZeros(t *testing.T) {
	ctx := context.Background()
	u := math.SmallestNonzeroFloat64
	negZero := math.Copysign(0, -1)
	for _, tc := range []struct{ a, b, want float64 }{
		{0, u, 0}, {u, 2 * u, 2 * u}, {2 * u, 3 * u, 2 * u}, {3 * u, 4 * u, 4 * u},
		{math.Ldexp(1, -1022) - u, math.Ldexp(1, -1022), math.Ldexp(1, -1022)},
		{1, math.Nextafter(1, 2), 1}, {math.Nextafter(1, 2), math.Nextafter(math.Nextafter(1, 2), 2), math.Nextafter(math.Nextafter(1, 2), 2)},
		{negZero, negZero, 0},
	} {
		rows := []pairedloss.Row{allValid(0, tc.a, 0), allValid(0, tc.b, 0)}
		got, err := pairedloss.ScoreRows(ctx, rows)
		mustOK(t, err)
		mustFloat(t, got.ModelMAE, tc.want, "tie mean")
		gain := -tc.want
		if gain == 0 {
			gain = 0
		}
		mustFloat(t, got.Gain, gain, "tie gain")
	}
	// Cancellation of wide, individually rounded deltas must not erase a unit.
	huge := math.Ldexp(1, 54)
	got, err := pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(0, 1, huge), allValid(0, huge, 2)})
	mustOK(t, err)
	mustFloat(t, got.Gain, .5, "gain from exact row losses")
	mustFloat(t, got.RowDelta[0], huge, "rounded delta")
	mustFloat(t, got.RowDelta[1], -huge+2, "rounded delta")
}

func TestScoreShapeAndPrecedence(t *testing.T) {
	ctx := context.Background()
	one := []float64{math.NaN()}
	zero := []float64{0}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		name       string
		ctx        context.Context
		y, m, b    []float64
		av, mv, bv []bool
		want       error
	}{
		{name: "nil", y: one, want: pairedloss.ErrInput},
		{name: "canceled", ctx: canceled, y: one, want: context.Canceled},
		{name: "model", ctx: ctx, y: one, b: zero, want: pairedloss.ErrShape},
		{name: "baseline", ctx: ctx, y: one, m: zero, want: pairedloss.ErrShape},
		{name: "actual-mask", ctx: ctx, y: one, m: zero, b: zero, av: []bool{}, want: pairedloss.ErrShape},
		{name: "model-mask", ctx: ctx, y: one, m: zero, b: zero, mv: []bool{true, true}, want: pairedloss.ErrShape},
		{name: "baseline-mask", ctx: ctx, y: one, m: zero, b: zero, bv: []bool{}, want: pairedloss.ErrShape},
		{name: "empty-invalid-mask", ctx: ctx, av: []bool{true}, want: pairedloss.ErrShape},
		{name: "actual", ctx: ctx, y: one, m: one, b: one, want: pairedloss.ErrValue},
		{name: "model-nonpair", ctx: ctx, y: one, m: one, b: one, av: []bool{false}, want: pairedloss.ErrValue},
		{name: "baseline-nonpair", ctx: ctx, y: one, m: one, b: one, av: []bool{false}, mv: []bool{false}, want: pairedloss.ErrValue},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := pairedloss.Score(tc.ctx, tc.y, tc.m, tc.b, tc.av, tc.mv, tc.bv)
			mustErrorIs(t, err, tc.want)
			mustResult(t, got, pairedloss.Result{})
		})
	}
	// Text is only diagnostic, not classification; verify named field and row order separately.
	got, err := pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(0, 0, 0), allValid(math.NaN(), math.Inf(1), math.Inf(-1))})
	mustErrorIs(t, err, pairedloss.ErrValue)
	mustResult(t, got, pairedloss.Result{})
	if err.Error() != fmt.Sprintf("Score row 1: actual: %v", pairedloss.ErrValue) {
		t.Fatalf("diagnostic=%v", err)
	}
	maxF := math.MaxFloat64
	got, err = pairedloss.ScoreRows(ctx, []pairedloss.Row{allValid(-maxF, maxF, -maxF), allValid(math.NaN(), 0, 0)})
	mustErrorIs(t, err, pairedloss.ErrRange)
	mustResult(t, got, pairedloss.Result{})
	if err.Error() != fmt.Sprintf("Score RowDelta[0]: %v", pairedloss.ErrRange) {
		t.Fatalf("diagnostic=%v", err)
	}
	for _, c := range []context.Context{nil, canceled} {
		got, err = pairedloss.ScoreRows(c, nil)
		if c == nil {
			mustErrorIs(t, err, pairedloss.ErrInput)
		} else {
			mustErrorIs(t, err, context.Canceled)
		}
		mustResult(t, got, pairedloss.Result{})
	}
}

func TestScoreAllMasksAndEmpty(t *testing.T) {
	ctx := context.Background()
	var nilResult *pairedloss.Result
	var nilable interface{ IsNil() bool } = nilResult
	if !nilable.IsNil() || (&pairedloss.Result{}).IsNil() {
		t.Fatal("nilability is pointer identity")
	}
	for _, nonNil := range []bool{false, true} {
		var mask []bool
		if nonNil {
			mask = []bool{}
		}
		got, err := pairedloss.Score(ctx, nil, nil, nil, mask, mask, mask)
		mustOK(t, err)
		mustResult(t, got, pairedloss.Result{RowDelta: []float64{}, Paired: []bool{}})
	}
	rows := make([]pairedloss.Row, 8)
	for i := range rows {
		rows[i] = pairedloss.Row{Actual: 1, Model: 2, Baseline: 3, ActualValid: i&1 != 0, ModelValid: i&2 != 0, BaselineValid: i&4 != 0}
		if !rows[i].ActualValid {
			rows[i].Actual = math.NaN()
		}
		if !rows[i].ModelValid {
			rows[i].Model = math.Inf(1)
		}
		if !rows[i].BaselineValid {
			rows[i].Baseline = math.Inf(-1)
		}
	}
	got, err := scoreColumns(ctx, rows)
	mustOK(t, err)
	mustResult(t, got, pairedloss.Result{Summary: pairedloss.Summary{Scheduled: 8, ActualCount: 4, ModelCount: 4, BaselineCount: 4, PairedCount: 1, Coverage: .25, ModelMAE: 1, BaseMAE: 2, Gain: 1, CoverageDefined: true, LossDefined: true}, RowDelta: []float64{0, 0, 0, 0, 0, 0, 0, 1}, Paired: []bool{false, false, false, false, false, false, false, true}})
	adapter, err := pairedloss.ScoreRows(ctx, rows)
	mustOK(t, err)
	mustResult(t, adapter, got)
}

func TestScoreCancellationAtScanAndPublication(t *testing.T) {
	rows := make([]pairedloss.Row, contextBlock+1)
	for i := range rows {
		rows[i] = allValid(1, .5, 0)
	}
	// Poll order: admission, index 0, index 256, before summary, after summary.
	for stop := 2; stop <= 5; stop++ {
		ctx := newCountingContext(stop)
		got, err := pairedloss.ScoreRows(ctx, rows)
		ctx.cancel()
		mustErrorIs(t, err, context.Canceled)
		mustResult(t, got, pairedloss.Result{})
		if ctx.polls != stop {
			t.Fatalf("polls=%d want %d", ctx.polls, stop)
		}
	}
	ctx := newCountingContext(3)
	got, err := pairedloss.ScoreRows(ctx, nil)
	ctx.cancel()
	mustErrorIs(t, err, context.Canceled)
	mustResult(t, got, pairedloss.Result{})
}
