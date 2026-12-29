// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"errors"
	"github.com/lvlath/go/ml/isotonic"
	"math/big"
	"testing"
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
func rat(p, t uint64) *big.Rat { return new(big.Rat).SetFrac64(int64(p), int64(t)) }

// oracle enumerates partitions of already ordered unique score knots.
// Binary squared loss at a block mean is P*(T-P)/T.
func oracle(r []isotonic.Observation) []isotonic.Block {
	var best []isotonic.Block
	var loss *big.Rat
	for mask := 0; mask < 1<<(len(r)-1); mask++ {
		var bs []isotonic.Block
		var b isotonic.Block
		v := new(big.Rat)
		valid := true
		for i, x := range r {
			if b.Rows == 0 {
				b.Low = x.Score
			}
			b.High = x.Score
			b.Rows++
			b.Knots++
			b.Total += x.Count
			b.Positives += uint64(x.Label) * x.Count
			if i == len(r)-1 || mask&(1<<i) != 0 {
				q := rat(b.Positives, b.Total)
				if len(bs) > 0 {
					p := bs[len(bs)-1]
					if rat(p.Positives, p.Total).Cmp(q) > 0 {
						valid = false
						break
					}
				}
				term := new(big.Rat).Mul(rat(b.Positives, b.Total), new(big.Rat).SetInt64(int64(b.Total-b.Positives)))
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
