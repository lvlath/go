// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"github.com/lvlath/go/ml/isotonic"
	"math"
	"math/rand"
	"testing"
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
