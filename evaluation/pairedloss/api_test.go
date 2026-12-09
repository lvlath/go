// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss_test verifies the explicit trace, summary and chunk boundaries.
// AI-Hints: do not treat summary-only success as proof that every row is publishable.
package pairedloss_test

import (
	"context"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

func TestSummaryFacadesAndZeroBaseline(t *testing.T) {
	ctx := context.Background()
	rows := []pairedloss.Row{allValid(2, 1, 0), allValid(-3, -4, 0), {Actual: math.NaN(), Model: 7, ModelValid: true, BaselineValid: true}, {Actual: 1, ActualValid: true, Model: math.Inf(1), BaselineValid: true}, allValid(0, 0, 0)}
	want, _, _ := oracleRat(rows)
	y, m, b, av, mv, bv := columns(rows)
	report, err := pairedloss.Summarize(ctx, y, m, b, av, mv, bv)
	mustOK(t, err)
	mustSummary(t, report, want.Summary)
	report, err = pairedloss.SummarizeRows(ctx, rows)
	mustOK(t, err)
	mustSummary(t, report, want.Summary)
	trace, err := pairedloss.ScoreZeroBaseline(ctx, y, m, av, mv)
	mustOK(t, err)
	mustResult(t, trace, want)
	trace, err = pairedloss.ScoreZeroBaseline(ctx, nil, nil, []bool{}, nil)
	mustOK(t, err)
	mustResult(t, trace, pairedloss.Result{RowDelta: []float64{}, Paired: []bool{}})
	report, err = pairedloss.SummarizeRows(ctx, nil)
	mustOK(t, err)
	mustSummary(t, report, pairedloss.Summary{})
	report, err = pairedloss.Summarize(ctx, nil, nil, nil, nil, nil, nil)
	mustOK(t, err)
	mustSummary(t, report, pairedloss.Summary{})
}

func TestSummaryFacadeErrorsAndRangeSeparation(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	one, bad := []float64{0}, []float64{math.NaN()}
	for _, tc := range []struct {
		ctx        context.Context
		y, m, b    []float64
		av, mv, bv []bool
		want       error
	}{
		{nil, bad, nil, nil, nil, nil, nil, pairedloss.ErrInput},
		{canceled, bad, nil, nil, nil, nil, nil, context.Canceled},
		{ctx, bad, one, nil, nil, nil, nil, pairedloss.ErrShape},
		{ctx, bad, one, one, []bool{}, nil, nil, pairedloss.ErrShape},
		{ctx, bad, one, one, nil, []bool{}, nil, pairedloss.ErrShape},
		{ctx, bad, one, one, nil, nil, []bool{}, pairedloss.ErrShape},
		{ctx, bad, one, one, nil, nil, nil, pairedloss.ErrValue},
	} {
		got, err := pairedloss.Summarize(tc.ctx, tc.y, tc.m, tc.b, tc.av, tc.mv, tc.bv)
		mustErrorIs(t, err, tc.want)
		mustSummary(t, got, pairedloss.Summary{})
	}
	for _, tc := range []struct {
		ctx  context.Context
		want error
	}{{nil, pairedloss.ErrInput}, {canceled, context.Canceled}} {
		got, err := pairedloss.SummarizeRows(tc.ctx, nil)
		mustErrorIs(t, err, tc.want)
		mustSummary(t, got, pairedloss.Summary{})
		trace, err := pairedloss.ScoreZeroBaseline(tc.ctx, bad, nil, nil, nil)
		mustErrorIs(t, err, tc.want)
		mustResult(t, trace, pairedloss.Result{})
	}
	trace, err := pairedloss.ScoreZeroBaseline(ctx, one, nil, nil, nil)
	mustErrorIs(t, err, pairedloss.ErrShape)
	mustResult(t, trace, pairedloss.Result{})
	trace, err = pairedloss.ScoreZeroBaseline(ctx, bad, one, nil, nil)
	mustErrorIs(t, err, pairedloss.ErrValue)
	mustResult(t, trace, pairedloss.Result{})
	// The first delta overflows; the two-row mean does not. Summary-only must not round it.
	rows := []pairedloss.Row{allValid(-math.MaxFloat64, math.MaxFloat64, -math.MaxFloat64), allValid(0, 0, 0)}
	want, _, _ := oracleRat(rows)
	got, err := pairedloss.SummarizeRows(ctx, rows)
	mustOK(t, err)
	mustSummary(t, got, want.Summary)
	y, m, b, av, mv, bv := columns(rows)
	got, err = pairedloss.Summarize(ctx, y, m, b, av, mv, bv)
	mustOK(t, err)
	mustSummary(t, got, want.Summary)
	trace, err = pairedloss.ScoreRows(ctx, rows)
	mustErrorIs(t, err, pairedloss.ErrRange)
	mustResult(t, trace, pairedloss.Result{})
	got, err = pairedloss.SummarizeRows(ctx, rows[:1])
	mustErrorIs(t, err, pairedloss.ErrRange)
	mustSummary(t, got, pairedloss.Summary{})
	// Summary-only proceeds past the wide row and reports a later invalid component.
	rows[1].Actual = math.NaN()
	got, err = pairedloss.SummarizeRows(ctx, rows)
	mustErrorIs(t, err, pairedloss.ErrValue)
	mustSummary(t, got, pairedloss.Summary{})
}

func TestAddRowsTransactionAndCancellation(t *testing.T) {
	ctx := context.Background()
	prefix := []pairedloss.Row{allValid(4, 3, 0), {}, allValid(-2, -1, 0)}
	rows := make([]pairedloss.Row, contextBlock+1)
	for i := range rows {
		rows[i] = allValid(float64(i), 0, 1)
	}
	a := fold(t, prefix)
	before := snapshot(t, &a)
	var missing *pairedloss.Accumulator
	mustErrorIs(t, missing.AddRows(ctx, rows), pairedloss.ErrInput)
	mustErrorIs(t, a.AddRows(nil, rows), pairedloss.ErrInput)
	mustState(t, &a, before)
	// Admission, index zero, index 256, final commit.
	for stop := 1; stop <= 4; stop++ {
		c := newCountingContext(stop)
		mustErrorIs(t, a.AddRows(c, rows), context.Canceled)
		c.cancel()
		mustState(t, &a, before)
		c = newCountingContext(stop)
		got, err := pairedloss.SummarizeRows(c, rows)
		c.cancel()
		mustErrorIs(t, err, context.Canceled)
		mustSummary(t, got, pairedloss.Summary{})
	}
	c := newCountingContext(5)
	got, err := pairedloss.SummarizeRows(c, rows)
	c.cancel()
	mustErrorIs(t, err, context.Canceled)
	mustSummary(t, got, pairedloss.Summary{})
	rows[len(rows)-1].Model = math.Inf(1)
	mustErrorIs(t, a.AddRows(ctx, rows), pairedloss.ErrValue)
	mustState(t, &a, before)
	rows[len(rows)-1].Model = 0
	mustOK(t, a.AddRows(ctx, nil))
	mustState(t, &a, before)
	mustOK(t, a.AddRows(ctx, rows))
	serial := fold(t, prefix)
	for _, r := range rows {
		mustOK(t, serial.Add(r))
	}
	mustState(t, &a, snapshot(t, &serial))
	// A late count overflow rolls back even the first valid row in the chunk.
	full := uint64(math.MaxUint64)
	prev := full - 1
	zero := new(big.Int)
	frame := makeFrame([5]uint64{prev, 0, 0, 0, 0}, zero, zero)
	mustOK(t, a.UnmarshalBinary(frame))
	mustErrorIs(t, a.AddRows(ctx, []pairedloss.Row{{}, {}}), pairedloss.ErrRange)
	mustState(t, &a, frame)
	mustOK(t, a.AddRows(ctx, []pairedloss.Row{{}}))
	mustState(t, &a, makeFrame([5]uint64{full, 0, 0, 0, 0}, zero, zero))
	// Component admission has precedence over count overflow on the same row.
	mustErrorIs(t, a.AddRows(ctx, []pairedloss.Row{allValid(math.NaN(), 0, 0)}), pairedloss.ErrValue)
	mustState(t, &a, makeFrame([5]uint64{full, 0, 0, 0, 0}, zero, zero))
}

func TestMagnitudeEveryFiniteExponent(t *testing.T) {
	// Exercise all binary64 exponent encodings, both signs and representative mantissas,
	// independently of the production mask/shift implementation. Include zero/subnormals.
	const exponentCount = 2047
	const fractionWidth = 52
	const sign = uint64(1) << 63
	fractions := []uint64{0, 1, (uint64(1) << fractionWidth) - 1}
	for exponent := uint64(0); exponent < exponentCount; exponent++ {
		for _, fraction := range fractions {
			raw := exponent<<fractionWidth | fraction
			v := math.Float64frombits(raw)
			neg := math.Float64frombits(raw | sign)
			rows := []pairedloss.Row{allValid(neg, v, neg), allValid(0, 0, 0)}
			want, _, ok := oracleRat(rows)
			if !ok {
				t.Fatalf("finite two-row mean at exponent %d", exponent)
			}
			got, err := pairedloss.SummarizeRows(context.Background(), rows)
			mustOK(t, err)
			mustSummary(t, got, want.Summary)
		}
	}
}
