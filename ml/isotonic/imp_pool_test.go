// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/ml/isotonic"
)

func TestTieBeforePool(t *testing.T) {
	r := []isotonic.Observation{obs(2, 1, 2), obs(1, 0, 2), obs(2, 0, 1), obs(3, 0, 1), obs(4, 1, 1)}
	f := fit(t, r)
	want := []isotonic.Block{{Low: 1, High: 1, Total: 2, Rows: 1, Knots: 1}, {Low: 2, High: 3, Positives: 2, Total: 4, Rows: 3, Knots: 2}, {Low: 4, High: 4, Positives: 1, Total: 1, Rows: 1, Knots: 1}}
	same(t, blocks(t, f), want)
	b := blocks(t, f)
	b[0].Total = 99
	r[0].Count = 99
	same(t, blocks(t, f), want)
}
func TestCascade(t *testing.T) {
	same(t, blocks(t, fit(t, []isotonic.Observation{obs(0, 1, 1), obs(1, 1, 1), obs(2, 0, 1), obs(3, 0, 1)})), []isotonic.Block{{Low: 0, High: 3, Positives: 2, Total: 4, Rows: 4, Knots: 4}})
}
func TestEqualFractions(t *testing.T) {
	b := blocks(t, fit(t, []isotonic.Observation{obs(0, 0, 1), obs(0, 1, 1), obs(1, 0, 2), obs(1, 1, 2)}))
	if len(b) != 1 || b[0].Total != 6 || b[0].Positives != 3 {
		t.Fatal(b)
	}
}
func TestExactComparison(t *testing.T) {
	const k = uint64(1 << 40)
	r := []isotonic.Observation{obs(0, 1, k), obs(0, 0, k+1), obs(1, 1, k+1), obs(1, 0, k+2)}
	b := blocks(t, fit(t, r))
	if len(b) != 2 || b[0].Positives != k || b[1].Positives != k+1 {
		t.Fatal(b)
	}
	for i := range r {
		r[i].Score = 1 - r[i].Score
	}
	if b = blocks(t, fit(t, r)); len(b) != 1 {
		t.Fatal(b)
	}
}
func TestOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(47))
	for k := 1; k <= 10; k++ {
		for trial := 0; trial < 30; trial++ {
			r := make([]isotonic.Observation, k)
			for i := range r {
				r[i] = obs(float64(i-5), uint8(rng.Intn(2)), uint64(1+rng.Intn(20)))
			}
			w := oracle(r)
			rng.Shuffle(k, func(i, j int) { r[i], r[j] = r[j], r[i] })
			same(t, blocks(t, fit(t, r)), w)
			for i := range r {
				r[i].Count *= 3
			}
			for i := range w {
				w[i].Total *= 3
				w[i].Positives *= 3
			}
			same(t, blocks(t, fit(t, r)), w)
		}
	}
}
func TestAdmission(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		ctx context.Context
		r   []isotonic.Observation
		e   error
	}{{nil, nil, isotonic.ErrNilContext}, {ctx, nil, isotonic.ErrEmpty}, {ctx, make([]isotonic.Observation, 1000001), isotonic.ErrResource}, {ctx, []isotonic.Observation{obs(math.NaN(), 2, 0)}, isotonic.ErrNaNInf}, {ctx, []isotonic.Observation{obs(0, 2, 0)}, isotonic.ErrLabel}, {ctx, []isotonic.Observation{obs(0, 0, 0)}, isotonic.ErrWeight}, {ctx, []isotonic.Observation{obs(0, 0, 1<<53+1)}, isotonic.ErrWeight}, {ctx, []isotonic.Observation{obs(0, 0, 1<<53), obs(1, 1, 1)}, isotonic.ErrResource}} {
		f, e := isotonic.Fit(tc.ctx, tc.r)
		checkErr(t, e, tc.e)
		if !f.IsNil() {
			t.Fatal("partial result")
		}
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	f, e := isotonic.Fit(c, nil)
	checkErr(t, e, context.Canceled)
	if f != nil {
		t.Fatal(f)
	}
}
func TestCancellation(t *testing.T) {
	r := make([]isotonic.Observation, 2048)
	for i := range r {
		r[i] = obs(float64(i), uint8(1-i%2), 1)
	}
	probe := &cancelAt{Context: context.Background(), limit: 100000}
	if _, e := isotonic.Fit(probe, r); e != nil {
		t.Fatal(e)
	}
	for i := 1; i <= probe.calls; i++ {
		c := &cancelAt{Context: context.Background(), limit: i}
		f, e := isotonic.Fit(c, r)
		checkErr(t, e, context.Canceled)
		if f != nil {
			t.Fatal("partial result", i)
		}
	}
}

// TestMixedKnotsOracle covers mixed-label ties, arbitrary row order and count scaling.
// Unlike a single binary row per score, these inputs exercise fractional comparisons.
func TestMixedKnotsOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(47011))
	for k := 1; k <= 10; k++ {
		for trial := 0; trial < 32; trial++ {
			rows := make([]isotonic.Observation, 0, 3*k)
			for j := 0; j < k; j++ {
				s := float64(j - 5)
				rows = append(rows, obs(s, 0, uint64(1+rng.Intn(97))), obs(s, 1, uint64(1+rng.Intn(97))))
				if j%2 == 0 {
					rows = append(rows, obs(s, uint8(rng.Intn(2)), uint64(1+rng.Intn(97))))
				}
			}
			rng.Shuffle(len(rows), func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
			want := oracle(rows)
			same(t, blocks(t, fit(t, rows)), want)
			for i := range rows {
				rows[i].Count *= 7
			}
			for i := range want {
				want[i].Total *= 7
				want[i].Positives *= 7
			}
			same(t, blocks(t, fit(t, rows)), want)
		}
	}
}

// TestCountSplittingAndCompactStorage preserves mathematical statistics when records
// are split into independent repetitions; Rows alone changes with representation.
func TestCountSplittingAndCompactStorage(t *testing.T) {
	original := []isotonic.Observation{obs(-1, 1, 6), obs(1, 0, 12)}
	expanded := make([]isotonic.Observation, 0, 18)
	for _, row := range original {
		for n := uint64(0); n < row.Count; n++ {
			expanded = append(expanded, obs(row.Score, row.Label, 1))
		}
	}
	a, b := blocks(t, fit(t, original)), blocks(t, fit(t, expanded))
	if len(a) != 1 || len(b) != 1 || a[0].Rows != 2 || b[0].Rows != 18 {
		t.Fatal(a, b)
	}
	a[0].Rows = b[0].Rows
	same(t, a, b)
	rows := make([]isotonic.Observation, 65536)
	for i := range rows {
		rows[i] = obs(float64(i), 0, 1)
	}
	f := fit(t, rows)
	if capacity := isotonic.BlockCapacityForTest(f); capacity != 1 {
		t.Fatalf("retained stack capacity=%d; want 1", capacity)
	}
}

// TestWeightCeiling verifies the exact admitted boundary and per-row diagnostic order.
func TestWeightCeiling(t *testing.T) {
	const ceiling = uint64(1) << 53
	f := fit(t, []isotonic.Observation{obs(-1, 0, ceiling-1), obs(1, 1, 1)})
	bs := blocks(t, f)
	if len(bs) != 2 || bs[0].Total+bs[1].Total != ceiling {
		t.Fatal(bs)
	}
	f = fit(t, []isotonic.Observation{obs(0, 1, ceiling)})
	if bs = blocks(t, f); bs[0].Total != ceiling || bs[0].Positives != ceiling {
		t.Fatal(bs)
	}
	for _, tc := range []struct {
		row  isotonic.Observation
		want error
	}{
		{obs(math.Inf(-1), 2, 0), isotonic.ErrNaNInf},
		{obs(0, 2, 0), isotonic.ErrLabel},
		{obs(0, 1, ^uint64(0)), isotonic.ErrWeight},
		{obs(0, 1, 1), isotonic.ErrResource},
	} {
		result, err := isotonic.Fit(context.Background(), []isotonic.Observation{obs(0, 0, ceiling), tc.row})
		checkErr(t, err, tc.want)
		if result != nil || err.Error() != "row 1: "+tc.want.Error() {
			t.Fatal(result, err)
		}
	}
}

// TestStableIndexPermutation checks signed-zero ties and original indices directly.
func TestStableIndexPermutation(t *testing.T) {
	rows := []isotonic.Observation{obs(2, 1, 1), obs(math.Copysign(0, -1), 0, 1), obs(-2, 0, 1), obs(0, 1, 1), obs(2, 0, 1), obs(math.SmallestNonzeroFloat64, 0, 1), obs(-math.SmallestNonzeroFloat64, 1, 1)}
	order, err := isotonic.OrderRowsForTest(context.Background(), rows)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{2, 6, 1, 3, 5, 0, 4}
	if len(order) != len(want) {
		t.Fatal(order)
	}
	for i := range want {
		if order[i] != want[i] {
			t.Fatal(order, want)
		}
	}
	if !math.Signbit(rows[1].Score) {
		t.Fatal("signed zero mutated")
	}
}
