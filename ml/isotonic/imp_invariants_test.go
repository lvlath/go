// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/ml/isotonic"
)

func TestInvariantRejection(t *testing.T) {
	ctx := context.Background()
	good := isotonic.Block{Low: 0, High: 0, Total: 1, Rows: 1, Knots: 1}
	for _, bs := range [][]isotonic.Block{nil, {{}}, {{Low: 1, High: 0, Total: 1, Rows: 1, Knots: 1}}, {good, good}, {{Low: 0, High: 0, Total: 2, Rows: 1, Knots: 1}}} {
		if e := isotonic.ValidateBlocksForTest(ctx, bs, good); !errors.Is(e, isotonic.ErrInvariant) {
			t.Fatal(bs, e)
		}
	}
	w := good
	w.Total = 2
	if e := isotonic.ValidateBlocksForTest(ctx, []isotonic.Block{good}, w); !errors.Is(e, isotonic.ErrInvariant) {
		t.Fatal(e)
	}
	r := []isotonic.Observation{{Score: 0, Count: 1}, {Score: 1, Count: 1}}
	for _, idx := range [][]int{nil, {-1, 0}, {0, 2}, {1, 0}} {
		if _, _, e := isotonic.PoolForTest(ctx, r, idx); !errors.Is(e, isotonic.ErrInvariant) {
			t.Fatal(idx, e)
		}
	}
	r[0].Label = 2
	if _, _, e := isotonic.PoolForTest(ctx, r, []int{0, 1}); !errors.Is(e, isotonic.ErrInvariant) {
		t.Fatal(e)
	}
	r = []isotonic.Observation{{Score: 0, Count: uint64(1 << 53)}, {Score: 1, Count: 1}}
	if _, _, e := isotonic.PoolForTest(ctx, r, []int{0, 1}); !errors.Is(e, isotonic.ErrInvariant) {
		t.Fatal(e)
	}
}

// TestCorruptOrderingAndTotals targets invariant checks unreachable from valid inputs.
func TestCorruptOrderingAndTotals(t *testing.T) {
	ctx := context.Background()
	rows := []isotonic.Observation{obs(0, 0, 1), obs(0, 1, 1), obs(1, 1, 1)}
	for _, order := range [][]int{{0, 0, 2}, {1, 0, 2}, {2, 0, 1}} {
		_, _, e := isotonic.PoolForTest(ctx, rows, order)
		checkErr(t, e, isotonic.ErrInvariant)
	}
	for _, bad := range []isotonic.Observation{obs(math.NaN(), 0, 1), obs(0, 0, 0), obs(0, 2, 1)} {
		_, _, e := isotonic.PoolForTest(ctx, []isotonic.Observation{bad}, []int{0})
		checkErr(t, e, isotonic.ErrInvariant)
	}
	a := isotonic.Block{Low: 0, High: 0, Total: 2, Positives: 1, Rows: 1, Knots: 1}
	b := a
	b.Low = 1
	b.High = 1
	want := isotonic.Block{Total: 4, Positives: 2, Rows: 2, Knots: 2}
	checkErr(t, isotonic.ValidateBlocksForTest(ctx, []isotonic.Block{a, b}, want), isotonic.ErrInvariant)
	b.Positives = 2
	want.Positives = 3
	if e := isotonic.ValidateBlocksForTest(ctx, []isotonic.Block{a, b}, want); e != nil {
		t.Fatal(e)
	}
	for _, bad := range []isotonic.Block{{}, {Total: 1, Rows: 2, Knots: 2}, {Total: 2, Positives: 3, Rows: 1, Knots: 1}, {Total: 1, Rows: 1, Knots: 2}} {
		checkErr(t, isotonic.ValidateBlocksForTest(ctx, []isotonic.Block{a}, bad), isotonic.ErrInvariant)
	}
	a.Low = math.Copysign(0, -1)
	checkErr(t, isotonic.ValidateBlocksForTest(ctx, []isotonic.Block{a, b}, want), isotonic.ErrInvariant)
}
