// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test checks public reports using independent exact oracles.
// The references deliberately do not calculate boundary mass as T-b*m.
package tailrisk_test

import (
	"context"
	"math"
	"math/big"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// reference contains exact evidence derived independently of the production kernel.
type reference struct {
	level                tailrisk.Level
	n, rank, worse, tied int
	v                    int64
	tail, boundary       string
	es                   *big.Rat
}

// canonicalLevel uses the rational library rather than the production Euclid loop.
func canonicalLevel(l tailrisk.Level) tailrisk.Level {
	a := big.NewRat(int64(l.Numerator), int64(l.Denominator))
	return tailrisk.Level{Numerator: uint32(a.Num().Uint64()), Denominator: uint32(a.Denom().Uint64())}
}

// expanded independently enumerates equal-weight subobservations.
// This reference is used only with small denominators and short arrays.
func expanded(x []int64, l tailrisk.Level) reference {
	l = canonicalLevel(l)
	b := int(l.Denominator)
	y := make([]int64, 0, len(x)*b) // The expansion oracle is restricted to small fixtures.
	for _, v := range x {
		for j := 0; j < b; j++ {
			y = append(y, v)
		}
	}
	slices.Sort(y)
	start := len(x) * int(l.Numerator)
	// The left quantile is the final subobservation at or below confidence.
	v := y[start-1]
	result := reference{level: l, n: len(x), rank: (start-1)/b + 1, v: v}
	for _, loss := range x {
		if loss > v {
			result.worse++
		} else if loss == v {
			result.tied++
		}
	}
	// Count the actual copies in the tail; no subtraction of strict mass.
	var sum, term big.Int
	boundary := int64(0)
	for _, loss := range y[start:] {
		sum.Add(&sum, term.SetInt64(loss))
		if loss == v {
			boundary++
		}
	}
	tail := int64(len(y) - start)
	result.tail = big.NewInt(tail).String()
	result.boundary = big.NewInt(boundary).String()
	result.es = new(big.Rat).SetFrac(&sum, big.NewInt(tail))
	return result
}

// integrated evaluates the quantile integral by rational interval intersection.
// It supports arbitrary uint32 denominators without expanding the observations.
func integrated(x []int64, l tailrisk.Level) reference {
	l = canonicalLevel(l)
	y := slices.Clone(x)
	slices.Sort(y)
	alpha := big.NewRat(int64(l.Numerator), int64(l.Denominator))
	n := int64(len(y))
	result := reference{level: l, n: len(y)}
	for i, v := range y {
		if big.NewRat(int64(i+1), n).Cmp(alpha) >= 0 {
			result.rank, result.v = i+1, v
			break
		}
	}
	var area, tail, boundary big.Rat
	for i, v := range y {
		if v > result.v {
			result.worse++
		} else if v == result.v {
			result.tied++
		}
		lo, hi := big.NewRat(int64(i), n), big.NewRat(int64(i+1), n)
		if lo.Cmp(alpha) < 0 {
			lo.Set(alpha)
		}
		if hi.Cmp(lo) <= 0 {
			continue
		}
		weight := new(big.Rat).Sub(hi, lo)
		tail.Add(&tail, weight)
		if v == result.v {
			boundary.Add(&boundary, weight)
		}
		area.Add(&area, new(big.Rat).Mul(weight, big.NewRat(v, 1)))
	}
	// Convert independently integrated probability masses to observation subunits.
	scale := new(big.Int).Mul(big.NewInt(n), big.NewInt(int64(l.Denominator)))
	scaleRat := new(big.Rat).SetInt(scale)
	result.tail = new(big.Rat).Mul(&tail, scaleRat).RatString()
	result.boundary = new(big.Rat).Mul(&boundary, scaleRat).RatString()
	result.es = new(big.Rat).Quo(&area, &tail)
	return result
}

// compute invokes the public facade and checks ownership before returning the report.
// Only successful calls belong here; negative controls invoke Compute directly.
func compute(t *testing.T, x []int64, l tailrisk.Level) tailrisk.Result {
	t.Helper()
	before := slices.Clone(x)
	r, err := tailrisk.Compute(context.Background(), x, l)
	if err != nil || !slices.Equal(x, before) {
		t.Fatalf("compute: %v; input changed=%t", err, !slices.Equal(x, before))
	}
	return r
}

// checkRat compares the exact reduced fraction and the binary64 bit pattern.
func checkRat(t *testing.T, r tailrisk.Result, want *big.Rat) {
	t.Helper()
	f, _ := want.Float64()
	if !r.Defined || r.ESNumerator != want.Num().String() || r.ESDenominator != want.Denom().String() || math.Float64bits(r.ES) != math.Float64bits(f) {
		t.Fatalf("result %+v; want %s (bits %016x)", r, want, math.Float64bits(f))
	}
}

// checkReference compares every observable witness, including canonical mass strings.
func checkReference(t *testing.T, r tailrisk.Result, want reference) {
	t.Helper()
	checkRat(t, r, want.es)
	if r.Level != want.level || r.N != want.n || r.Rank != want.rank || r.VaR != want.v || r.StrictlyWorse != want.worse || r.Tied != want.tied || r.TailMass != want.tail || r.BoundaryMass != want.boundary {
		t.Fatalf("witness mismatch: got %+v; want %+v", r, want)
	}
}

// pollContext deterministically cancels on a selected logical checkpoint.
// It is used sequentially, never shared across concurrent computations.
type pollContext struct {
	context.Context
	cancel      context.CancelFunc
	calls, stop int
}

// newPollContext retains the standard context cancellation contract, including Done.
func newPollContext(stop int) *pollContext {
	ctx, cancel := context.WithCancel(context.Background())
	return &pollContext{Context: ctx, cancel: cancel, stop: stop}
}

// Err increments the logical checkpoint before observing the embedded context.
// Once the selected checkpoint is reached, cancellation remains permanent.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

const (
	benchEqualValue    = int64(17)
	benchOutlierStride = 101
	benchOutlierValue  = int64(1000000)
)

// benchmarkLosses constructs a known shape before the benchmark timer starts.
// Each profile retains exactly n signed integer observations.
func benchmarkLosses(n int, profile string) []int64 {
	x := make([]int64, n)
	for i := range x {
		switch profile {
		case "ascending":
			x[i] = int64(i)
		case "descending":
			x[i] = int64(n - i)
		case "equal":
			x[i] = benchEqualValue
		case "outliers":
			if i%benchOutlierStride == 0 {
				x[i] = benchOutlierValue
			}
		}
	}
	return x
}

// verifyBenchmark checks the actual fixture values and a separately calculated
// rank witness before timing. It intentionally does not add an oracle to b.N.
func verifyBenchmark(b *testing.B, x []int64, profile string, level tailrisk.Level) {
	b.Helper()
	n := len(x)
	for i, v := range x {
		var want int64
		switch profile {
		case "ascending":
			want = int64(i)
		case "descending":
			want = int64(n - i)
		case "equal":
			want = benchEqualValue
		case "outliers":
			if i%benchOutlierStride == 0 {
				want = benchOutlierValue
			}
		default:
			b.Fatalf("unknown benchmark profile %q", profile)
		}
		if v != want {
			b.Fatalf("%s row %d: got %d want %d", profile, i, v, want)
		}
	}
	// The benchmark shapes and denominators are small enough for uint64 products.
	a, bden := uint64(level.Numerator), uint64(level.Denominator)
	rank := int((uint64(n)*a + bden - 1) / bden)
	var v int64
	switch profile {
	case "ascending":
		v = int64(rank - 1)
	case "descending":
		v = int64(rank)
	case "equal":
		v = benchEqualValue
	case "outliers":
		if rank > n-(n+benchOutlierStride-1)/benchOutlierStride {
			v = benchOutlierValue
		}
	}
	r, err := tailrisk.Compute(context.Background(), x, level)
	if err != nil || !r.Defined || r.N != n || r.Rank != rank || r.VaR != v {
		b.Fatalf("%s invalid benchmark report %+v %v", profile, r, err)
	}
}
