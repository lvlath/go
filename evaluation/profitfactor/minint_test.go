// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor_test protects signed-extreme and nearest-even arithmetic.
// AI-Hints: use exact expected bits, not an epsilon that conceals double rounding.
package profitfactor_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/evaluation/profitfactor"
)

// TestProfitFactor_MinInt64AbsSafety checks the exact positive magnitude of the smallest signed operand.
func TestProfitFactor_MinInt64AbsSafety(t *testing.T) {
	got, err := profitfactor.Compute(context.Background(), []int64{math.MinInt64})
	mustResult(t, got, err, profitfactor.Result{Valid: true, GrossProfitUnits: "0", GrossLossUnits: "9223372036854775808", Losses: 1})
}

// TestProfitFactor_HugeSumBigInt checks exact accumulation beyond signed machine range.
func TestProfitFactor_HugeSumBigInt(t *testing.T) {
	got, err := profitfactor.Compute(context.Background(), []int64{math.MaxInt64, math.MaxInt64, -1})
	mustResult(t, got, err, profitfactor.Result{Value: 0x1p64, Valid: true, GrossProfitUnits: "18446744073709551614", GrossLossUnits: "1", Wins: 2, Losses: 1})
}

// TestProfitFactor_NearUnityCancellation locks correct rounding to one without losing the exact monetary difference.
func TestProfitFactor_NearUnityCancellation(t *testing.T) {
	got, err := profitfactor.Compute(context.Background(), []int64{math.MaxInt64, math.MinInt64})
	mustResult(t, got, err, profitfactor.Result{Value: 1, Valid: true, GrossProfitUnits: "9223372036854775807", GrossLossUnits: "9223372036854775808", Wins: 1, Losses: 1})
}

// TestProfitFactor_BothSumsBeyondUint64 checks independent carries beyond both machine integer domains.
func TestProfitFactor_BothSumsBeyondUint64(t *testing.T) {
	input := []int64{math.MaxInt64, math.MinInt64, math.MaxInt64, math.MinInt64, math.MaxInt64, math.MinInt64, 0}
	got, err := profitfactor.Compute(context.Background(), input)
	mustResult(t, got, err, profitfactor.Result{Value: 1, Valid: true, GrossProfitUnits: "27670116110564327421", GrossLossUnits: "27670116110564327424", Wins: 3, Losses: 3, Flat: 1})
	mustOracle(t, input)
}

// TestProfitFactor_RationalRounding anchors ties, non-dyadic ratios and premature-conversion regressions.
func TestProfitFactor_RationalRounding(t *testing.T) {
	const denominator = int64(1 << 53)
	for _, tc := range []struct {
		name  string
		input []int64
		want  float64
	}{
		{"even_lower_tie", []int64{denominator + 1, -denominator}, 1},
		{"even_upper_tie", []int64{denominator + 3, -denominator}, math.Float64frombits(0x3ff0000000000002)},
		{"below_one_tie", []int64{2*denominator - 1, -2 * denominator}, 1},
		{"double_rounding_regression", []int64{denominator + 1, -(denominator + 2)}, math.Nextafter(1, 0)},
		{"small_positive", []int64{1, math.MinInt64}, 0x1p-63},
		{"ordinary_non_dyadic", []int64{2, -3}, 2.0 / 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := mustOracle(t, tc.input)
			if math.Float64bits(got.Value) != math.Float64bits(tc.want) {
				t.Fatalf("PF %.17g (%016x), want %.17g (%016x)", got.Value, math.Float64bits(got.Value), tc.want, math.Float64bits(tc.want))
			}
		})
	}
}

// TestProfitFactor_RoundedUnityIsNotExactBreakEven checks all three exact balance
// signs even when the public float is indistinguishable at binary64 precision.
func TestProfitFactor_RoundedUnityIsNotExactBreakEven(t *testing.T) {
	for _, tc := range []struct {
		trades []int64
		sign   int
	}{
		{[]int64{math.MaxInt64, math.MinInt64}, -1},
		{[]int64{math.MaxInt64, -math.MaxInt64}, 0},
		{[]int64{math.MaxInt64, 2, math.MinInt64}, 1},
	} {
		r := mustOracle(t, tc.trades)
		p := mustCanonical(t, r.GrossProfitUnits)
		l := mustCanonical(t, r.GrossLossUnits)
		if math.Float64bits(r.Value) != math.Float64bits(1) || p.Cmp(l) != tc.sign {
			t.Fatalf("rounded unity hid wrong exact balance: %+v, want sign %d", r, tc.sign)
		}
	}
}
