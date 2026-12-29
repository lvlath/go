// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"sort"
	"testing"

	"github.com/lvlath/go/ml/isotonic"
)

func fit(t *testing.T, r []isotonic.Observation) *isotonic.FitResult {
	t.Helper()
	f, e := isotonic.Fit(context.Background(), r)
	if e != nil {
		t.Fatal(e)
	}
	return f
}
func blocks(t *testing.T, f *isotonic.FitResult) []isotonic.Block {
	t.Helper()
	b, e := f.Blocks()
	if e != nil {
		t.Fatal(e)
	}
	return b
}
func checkErr(t *testing.T, e, w error) {
	t.Helper()
	if !errors.Is(e, w) {
		t.Fatalf("error %v; want %v", e, w)
	}
}
func obs(s float64, y uint8, c uint64) isotonic.Observation {
	return isotonic.Observation{Score: s, Label: y, Count: c}
}
func same(t *testing.T, a, b []isotonic.Block) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%+v != %+v", a, b)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("block %d: %+v != %+v", i, a[i], b[i])
		}
	}
}

// rat builds an independent exact ratio using unsigned integers.
func rat(p, t uint64) *big.Rat {
	return new(big.Rat).SetFrac(new(big.Int).SetUint64(p), new(big.Int).SetUint64(t))
}

// oracle groups by exact score in a map, sorts its keys independently, then
// enumerates all contiguous partitions of those knots. It does not implement PAVA.
// Binary squared loss at a block mean is P*(T-P)/T.
func oracle(r []isotonic.Observation) []isotonic.Block {
	groups := make(map[float64]isotonic.Block)
	for _, x := range r {
		key := x.Score
		if key == 0 {
			key = 0
		}
		g := groups[key]
		g.Low, g.High, g.Knots = key, key, 1
		g.Rows++
		g.Total += x.Count
		g.Positives += uint64(x.Label) * x.Count
		groups[key] = g
	}
	keys := make([]float64, 0, len(groups))
	for key := range groups {
		keys = append(keys, key)
	}
	sort.Float64s(keys)
	var best []isotonic.Block
	var loss *big.Rat
	for mask := 0; mask < 1<<(len(keys)-1); mask++ {
		var bs []isotonic.Block
		var b isotonic.Block
		v := new(big.Rat)
		valid := true
		for i, key := range keys {
			x := groups[key]
			if b.Rows == 0 {
				b.Low = key
			}
			b.High = key
			b.Rows += x.Rows
			b.Knots++
			b.Total += x.Total
			b.Positives += x.Positives
			if i == len(keys)-1 || mask&(1<<i) != 0 {
				q := rat(b.Positives, b.Total)
				if len(bs) > 0 {
					p := bs[len(bs)-1]
					if rat(p.Positives, p.Total).Cmp(q) > 0 {
						valid = false
						break
					}
				}
				term := new(big.Rat).Mul(rat(b.Positives, b.Total), rat(b.Total-b.Positives, 1))
				v.Add(v, term)
				bs = append(bs, b)
				b = isotonic.Block{}
			}
		}
		if valid && (loss == nil || v.Cmp(loss) < 0 || (v.Cmp(loss) == 0 && len(bs) < len(best))) {
			best, loss = bs, v
		}
	}
	return best
}

type cancelAt struct {
	context.Context
	calls, limit int
}

func (c *cancelAt) Err() error {
	c.calls++
	if c.calls >= c.limit {
		return context.Canceled
	}
	return nil
}

// gapOracle uses barycentric weights directly instead of the production delta form.
// Endpoints are exact binary64 values, and only the complete rational result is rounded.
func gapOracle(score float64, left, right isotonic.Block) float64 {
	x := new(big.Rat).SetFloat64(score)
	lo := new(big.Rat).SetFloat64(left.High)
	hi := new(big.Rat).SetFloat64(right.Low)
	a := new(big.Rat).Mul(new(big.Rat).Sub(hi, x), rat(left.Positives, left.Total))
	b := new(big.Rat).Mul(new(big.Rat).Sub(x, lo), rat(right.Positives, right.Total))
	q := new(big.Rat).Quo(new(big.Rat).Add(a, b), new(big.Rat).Sub(hi, lo))
	v, _ := q.Float64()
	return v
}

// assertPrediction compares the entire public artifact, including probability bits.
func assertPrediction(t *testing.T, p *isotonic.PredictionResult, err error, want isotonic.PredictionResult) {
	t.Helper()
	if err != nil || p == nil {
		t.Fatalf("prediction=%v error=%v", p, err)
	}
	if math.Float64bits(p.Probability) != math.Float64bits(want.Probability) ||
		p.LowerBlock != want.LowerBlock || p.UpperBlock != want.UpperBlock || p.Outside != want.Outside {
		t.Fatalf("prediction=%+v (%016x), want %+v (%016x)", p, math.Float64bits(p.Probability), want, math.Float64bits(want.Probability))
	}
}
