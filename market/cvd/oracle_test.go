// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File oracle_test.go compares the fixed-width kernel with exact integer arithmetic.
// Fixtures deliberately include successful long paths, invalid sides and overflow at every channel.

package cvd_test

import (
	"context"
	"encoding/binary"
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/lvlath/go/market/cvd"
)

// oracle computes exact per-record contributions and prefixes using arbitrary precision.
// It independently tracks completeness with a boolean latch rather than deriving it from the sum.
// Inputs must already have a valid shape, anchor and options; separate tests cover their precedence.
// Complexity: O(n) output and bounded integer work for the admitted 64-bit prefixes.
func oracle(ts []cvd.Trade, reset []bool, opts cvd.Options) (*cvd.Result, error) {
	n := len(ts)
	r := &cvd.Result{
		Delta: make([]int64, n), Cumulative: make([]int64, n),
		UnknownVolume: make([]uint64, n), Valid: make([]bool, n),
		Complete: make([]bool, n), Method: opts.Method,
	}
	var c, u, d big.Int
	complete := true
	for i, x := range ts {
		if reset[i] {
			c.SetInt64(0)
			u.SetInt64(0)
			complete = true
		}
		d.SetUint64(x.Volume) // Admit the full storage domain before applying a sign.
		switch x.Side {
		case cvd.Sell:
			d.Neg(&d) // Arbitrary precision avoids the signed endpoint asymmetry internally.
		case cvd.Unknown:
			if opts.UnknownPolicy == cvd.RejectUnknown {
				return nil, cvd.ErrSide
			}
			u.Add(&u, &d)
			if x.Volume != 0 {
				complete = false
			}
			d.SetInt64(0)
		case cvd.Buy:
			// d already contains the nonnegative quantity.
		default:
			return nil, cvd.ErrSide
		}
		c.Add(&c, &d) // Exact addition; representation is checked independently afterward.
		if !d.IsInt64() || !c.IsInt64() || !u.IsUint64() {
			return nil, cvd.ErrOverflow
		}
		r.Delta[i], r.Cumulative[i], r.UnknownVolume[i] = d.Int64(), c.Int64(), u.Uint64()
		r.Valid[i], r.Complete[i] = true, complete
	}
	return r, nil
}

// compareOracle checks every output or error identity without reusing production arithmetic.
// Complexity: O(n) time and output space; failure checks also verify untouched inputs.
func compareOracle(t *testing.T, ts []cvd.Trade, r []bool, opts cvd.Options) {
	t.Helper()
	want, wantErr := oracle(ts, r, opts)
	if wantErr != nil {
		fail(context.Background(), t, ts, r, opts, wantErr)
		return
	}
	got, err := cvd.Compute(context.Background(), ts, r, opts)
	if err != nil {
		t.Fatal(err)
	}
	equal(t, got, want)
}

// TestCVD_Oracle compares a fixed seed across benign, edge-heavy and malformed records.
// Known-only cases exercise successful strict batches rather than rejecting almost every fixture early.
func TestCVD_Oracle(t *testing.T) {
	const cases = 4000
	const seed = 41
	rng := rand.New(rand.NewSource(seed))
	boundaries := []uint64{0, 1, math.MaxInt64 - 1, math.MaxInt64, 1 << 63, 1<<63 + 1, math.MaxUint64 - 1, math.MaxUint64}
	for k := 0; k < cases; k++ {
		ts, r := fixture(rng.Intn(96), 7)
		opts := cvd.Options{Method: cvd.Method(k%4 + 1), UnknownPolicy: cvd.UnknownPolicy(k / 4 % 2)}
		for i := range ts {
			// Alternate benign known-only, mixed valid, edge-heavy and invalid-side workloads.
			switch k / 8 % 4 {
			case 0:
				ts[i] = trade(cvd.Side(rng.Intn(2)+1), uint64(rng.Intn(100)))
			case 1:
				ts[i] = trade(cvd.Side(rng.Intn(3)), uint64(rng.Intn(100)))
			case 2:
				ts[i] = trade(cvd.Side(rng.Intn(3)), boundaries[rng.Intn(len(boundaries))])
			default:
				ts[i] = trade(cvd.Side(rng.Intn(5)), rng.Uint64())
			}
			if i > 0 {
				r[i] = rng.Intn(5) == 0
			}
		}
		compareOracle(t, ts, r, opts)
	}
}

// FuzzCompute decodes full-width quantities and explicit anchors from arbitrary bytes.
// Both policies and all four method labels are reached, and every output is checked against the oracle.
func FuzzCompute(f *testing.F) {
	const recordBytes = 9 // One side/reset byte plus an exact 8-byte volume.
	f.Add([]byte{0})
	f.Add([]byte{0, 2, 0, 0, 0, 0, 0, 0, 0, 128}) // Strict Sell(2^63).
	f.Add([]byte{1, 1, 0, 0, 0, 0, 0, 0, 0, 128}) // Tracked Buy(2^63).
	f.Add([]byte{1, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 1, 0, 0, 0, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) == 0 || len(data) > 4096 {
			t.Skip()
		}
		control := data[0]
		opts := cvd.Options{Method: cvd.Method((control>>1)%4 + 1), UnknownPolicy: cvd.UnknownPolicy(control & 1)}
		data = data[1:]
		ts, r := fixture(len(data)/recordBytes, 17)
		for i := range ts {
			start := i * recordBytes
			flags := data[start]
			volume := binary.LittleEndian.Uint64(data[start+1 : start+recordBytes])
			ts[i] = trade(cvd.Side(flags&3), volume)
			r[i] = i == 0 || flags&4 != 0
		}
		compareOracle(t, ts, r, opts)
	})
}
