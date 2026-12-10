// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File test_helper_test.go centralizes procedural fixtures and typed assertions.
package pairedloss_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

// Wire constants are independent test expectations, not imported implementation details.
const (
	pllMagic       = "PLL1"
	pllSize        = 586
	pllSumBytes    = 271
	pllCountBytes  = 8
	pllCountOffset = 4
	pllModelOffset = 44
	pllBaseOffset  = 315
	dyadicScale    = 1074
	widePrecision  = 2304
	contextBlock   = 256
	randomSeed     = 20261204
)

func mustErrorIs(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error=%v want errors.Is(%v)", err, want)
	}
}
func mustOK(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func mustFloat(t *testing.T, got, want float64, field string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %.17g (%016x), want %.17g (%016x)", field, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}
func mustSummary(t *testing.T, got, want pairedloss.Summary) {
	t.Helper()
	if got.Scheduled != want.Scheduled || got.ActualCount != want.ActualCount || got.ModelCount != want.ModelCount || got.BaselineCount != want.BaselineCount || got.PairedCount != want.PairedCount || got.CoverageDefined != want.CoverageDefined || got.LossDefined != want.LossDefined {
		t.Fatalf("summary metadata got %+v want %+v", got, want)
	}
	mustFloat(t, got.Coverage, want.Coverage, "Coverage")
	mustFloat(t, got.ModelMAE, want.ModelMAE, "ModelMAE")
	mustFloat(t, got.BaseMAE, want.BaseMAE, "BaseMAE")
	mustFloat(t, got.Gain, want.Gain, "Gain")
}
func mustResult(t *testing.T, got, want pairedloss.Result) {
	t.Helper()
	mustSummary(t, got.Summary, want.Summary)
	if (got.RowDelta == nil) != (want.RowDelta == nil) || (got.Paired == nil) != (want.Paired == nil) || len(got.RowDelta) != len(want.RowDelta) || len(got.Paired) != len(want.Paired) {
		t.Fatalf("trace shape got %+v want %+v", got, want)
	}
	for i, v := range want.RowDelta {
		mustFloat(t, got.RowDelta[i], v, "RowDelta")
	}
	for i, v := range want.Paired {
		if got.Paired[i] != v {
			t.Fatalf("Paired[%d]=%v want %v", i, got.Paired[i], v)
		}
	}
}
func allValid(y, m, b float64) pairedloss.Row {
	return pairedloss.Row{Actual: y, Model: m, Baseline: b, ActualValid: true, ModelValid: true, BaselineValid: true}
}
func fold(t testing.TB, rows []pairedloss.Row) pairedloss.Accumulator {
	t.Helper()
	var a pairedloss.Accumulator
	for _, r := range rows {
		mustOK(t, a.Add(r))
	}
	return a
}
func snapshot(t testing.TB, a *pairedloss.Accumulator) []byte {
	t.Helper()
	b, err := a.MarshalBinary()
	mustOK(t, err)
	return b
}
func mustState(t *testing.T, a *pairedloss.Accumulator, want []byte) {
	t.Helper()
	if !bytes.Equal(snapshot(t, a), want) {
		t.Fatal("checkpoint bytes differ")
	}
}
func columns(rows []pairedloss.Row) (y, m, b []float64, av, mv, bv []bool) {
	n := len(rows)
	y, m, b = make([]float64, n), make([]float64, n), make([]float64, n)
	av, mv, bv = make([]bool, n), make([]bool, n), make([]bool, n)
	for i, r := range rows {
		y[i], m[i], b[i] = r.Actual, r.Model, r.Baseline
		av[i], mv[i], bv[i] = r.ActualValid, r.ModelValid, r.BaselineValid
	}
	return
}
func scoreColumns(ctx context.Context, rows []pairedloss.Row) (pairedloss.Result, error) {
	y, m, b, av, mv, bv := columns(rows)
	return pairedloss.Score(ctx, y, m, b, av, mv, bv)
}
func makeFrame(counts [5]uint64, model, base *big.Int) []byte {
	data := make([]byte, pllSize)
	copy(data, pllMagic)
	for i, c := range counts {
		binary.BigEndian.PutUint64(data[pllCountOffset+i*pllCountBytes:], c)
	}
	model.FillBytes(data[pllModelOffset:pllBaseOffset])
	base.FillBytes(data[pllBaseOffset:])
	return data
}
func setCount(data []byte, idx int, n uint64) {
	binary.BigEndian.PutUint64(data[pllCountOffset+idx*pllCountBytes:], n)
}
func exactUnits(v float64) *big.Int {
	// big.Float scaling preserves the finite 53-bit input exactly; integer conversion is exact.
	f := new(big.Float).SetFloat64(v)
	f.SetMantExp(f, dyadicScale)
	n, _ := f.Int(nil)
	return n
}
func maxLossUnits() *big.Int { return new(big.Int).Lsh(exactUnits(math.MaxFloat64), 1) }

// countingContext makes cancellation deterministic at the selected Err poll.
// It is used synchronously and has the standard context cancellation channel.
type countingContext struct {
	context.Context
	cancel      context.CancelFunc
	polls, stop int
}

func newCountingContext(stop int) *countingContext {
	ctx, cancel := context.WithCancel(context.Background())
	return &countingContext{Context: ctx, cancel: cancel, stop: stop}
}
func (c *countingContext) Err() error {
	c.polls++
	if c.polls == c.stop {
		c.cancel()
	}
	return c.Context.Err()
}
