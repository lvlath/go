// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk_test verifies the public cohort contract with typed assertions.
// Numerical reference arithmetic is independent of the production recurrence.
package competingrisk_test

import (
	"context"
	"math"
	"math/big"
	"sort"
	"testing"

	"github.com/lvlath/go/evaluation/competingrisk"
)

// estimate computes a complete public curve or stops the owning test.
func estimate(t *testing.T, rows []competingrisk.Subject) *competingrisk.CurveResult {
	t.Helper()
	c, e := competingrisk.Estimate(context.Background(), rows, len(rows))
	if e != nil {
		t.Fatal(e)
	}
	return c
}

// closeTo checks finite probabilities against an independently computed absolute tolerance.
func closeTo(t *testing.T, a, b float64) {
	t.Helper()
	if math.IsNaN(a) || math.IsInf(a, 0) || math.Abs(a-b) > 5e-14 {
		t.Fatalf("got %.17g want %.17g", a, b)
	}
}

// compare checks exact structural evidence separately from rounded probabilities.
func compare(t *testing.T, a, b competingrisk.Point) {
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
func oracle(rows []competingrisk.Subject) []competingrisk.Point {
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
	out := make([]competingrisk.Point, 0, len(ts))
	for _, t := range ts {
		p := competingrisk.Point{Time: t}
		for _, r := range rows {
			if r.Duration >= t {
				p.AtRisk++
			}
			if r.Duration == t {
				switch r.Cause {
				case competingrisk.First:
					p.FirstCount++
				case competingrisk.Second:
					p.SecondCount++
				case competingrisk.Censor:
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

// row constructs one value-only subject without implicit time conversion.
func row(t int64, c competingrisk.Cause) competingrisk.Subject {
	return competingrisk.Subject{Duration: t, Cause: c}
}
