// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package orderbook_test

import (
	"context"
	"errors"
	"github.com/lvlath/go/market/orderbook"
	"math/big"
	"testing"
)

func book(n, m int) ([]orderbook.Level, []orderbook.Level) {
	b := make([]orderbook.Level, n)
	a := make([]orderbook.Level, m)
	for i := range b {
		b[i] = orderbook.Level{PriceTick: 200000 - int64(i)*2, VolumeLots: uint64(i%7 + 1)}
	}
	for i := range a {
		a[i] = orderbook.Level{PriceTick: 200002 + int64(i)*3, VolumeLots: uint64(i%5 + 1)}
	}
	return b, a
}
func mustErrorIs(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error=%v want %v", err, want)
	}
}
func analyze(t testing.TB, b, a []orderbook.Level, k int) *orderbook.SnapshotResult {
	t.Helper()
	r, e := orderbook.Analyze(context.Background(), b, a, k)
	if e != nil || r == nil {
		t.Fatalf("Analyze: %v", e)
	}
	return r
}
func metrics(t testing.TB, r *orderbook.SnapshotResult) orderbook.Metrics {
	t.Helper()
	m, e := r.Metrics()
	if e != nil {
		t.Fatal(e)
	}
	return m
}
func rat(t *testing.T, r *big.Rat, s string) {
	t.Helper()
	if r == nil || r.RatString() != s {
		t.Fatalf("rat=%v want %s", r, s)
	}
}
func cross(t *testing.T, r *big.Rat, n, d *big.Int) {
	t.Helper()
	if r == nil || r.Denom().Sign() <= 0 || new(big.Int).Mul(r.Num(), d).Cmp(new(big.Int).Mul(n, r.Denom())) != 0 {
		t.Fatalf("bad rational %v want %s/%s", r, n, d)
	}
}

// Counting context deterministically cancels at a specific polling boundary.
type counting struct {
	context.Context
	calls, stop int
}

func (c *counting) Err() error {
	c.calls++
	if c.calls >= c.stop {
		return context.Canceled
	}
	return nil
}

// unitOracle expands small lots instead of using weighted products.
func unitOracle(b, a []orderbook.Level, k int) (*big.Rat, *big.Rat) {
	var sum, count, bc, ac int64
	for j := uint64(0); j < b[0].VolumeLots; j++ {
		sum += a[0].PriceTick
		count++
	}
	for j := uint64(0); j < a[0].VolumeLots; j++ {
		sum += b[0].PriceTick
		count++
	}
	for i := 0; i < k; i++ {
		for j := uint64(0); j < b[i].VolumeLots; j++ {
			bc++
		}
		for j := uint64(0); j < a[i].VolumeLots; j++ {
			ac++
		}
	}
	return big.NewRat(sum, count), big.NewRat(bc-ac, bc+ac)
}
