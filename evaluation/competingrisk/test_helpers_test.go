// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package competingrisk_test

import (
	"context"
	cr "github.com/lvlath/go/evaluation/competingrisk"
	"math"
	"math/big"
	"sort"
	"testing"
)

func estimate(t *testing.T, rows []cr.Subject) *cr.CurveResult {
	t.Helper()
	c, e := cr.Estimate(context.Background(), rows, len(rows))
	if e != nil {
		t.Fatal(e)
	}
	return c
}
func closeTo(t *testing.T, a, b float64) {
	t.Helper()
	if math.IsNaN(a) || math.Abs(a-b) > 5e-14 {
		t.Fatalf("got %.17g want %.17g", a, b)
	}
}
func compare(t *testing.T, a, b cr.Point) {
	t.Helper()
	closeTo(t, a.Survival, b.Survival)
	closeTo(t, a.FirstCIF, b.FirstCIF)
	closeTo(t, a.SecondCIF, b.SecondCIF)
	a.Survival = 0
	a.FirstCIF = 0
	a.SecondCIF = 0
	b.Survival = 0
	b.FirstCIF = 0
	b.SecondCIF = 0
	if a != b {
		t.Fatalf("counts: %+v != %+v", a, b)
	}
}

// oracle rescans the original cohort for each time and multiplies full rational matrices.
func oracle(rows []cr.Subject) []cr.Point {
	times := map[int64]bool{}
	for _, r := range rows {
		times[r.Duration] = true
	}
	ts := make([]int64, 0, len(times))
	for t := range times {
		ts = append(ts, t)
	}
	sort.Slice(ts, func(i, j int) bool { return ts[i] < ts[j] })
	v := [3]big.Rat{}
	v[0].SetInt64(1)
	out := make([]cr.Point, 0, len(ts))
	for _, t := range ts {
		p := cr.Point{Time: t}
		for _, r := range rows {
			if r.Duration >= t {
				p.AtRisk++
			}
			if r.Duration == t {
				switch r.Cause {
				case cr.First:
					p.FirstCount++
				case cr.Second:
					p.SecondCount++
				case cr.Censor:
					p.Censored++
				}
			}
		}
		var mat [3][3]big.Rat
		y := int64(p.AtRisk)
		mat[0][0].SetFrac64(y-int64(p.FirstCount+p.SecondCount), y)
		mat[0][1].SetFrac64(int64(p.FirstCount), y)
		mat[0][2].SetFrac64(int64(p.SecondCount), y)
		mat[1][1].SetInt64(1)
		mat[2][2].SetInt64(1)
		var next [3]big.Rat
		for j := range next {
			for i := range v {
				var x big.Rat
				x.Mul(&v[i], &mat[i][j])
				next[j].Add(&next[j], &x)
			}
		}
		v = next
		p.Survival, _ = v[0].Float64()
		p.FirstCIF, _ = v[1].Float64()
		p.SecondCIF, _ = v[2].Float64()
		out = append(out, p)
	}
	return out
}
func row(t int64, c cr.Cause) cr.Subject { return cr.Subject{Duration: t, Cause: c} }
