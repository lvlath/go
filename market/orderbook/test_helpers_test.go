// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook_test uses public admission, typed comparisons and independent numerical oracles.
// Small fixtures are engineered in Go; never use the production kernel as an oracle.
package orderbook_test

import (
	"context"
	"errors"
	"math/big"
	"testing"

	"github.com/lvlath/go/market/orderbook"
)

// book builds sparse deterministic sides for size and phase-boundary tests.
// The price origin supports all MaxLevels ranks; lot sums are small and representable.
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

// mustErrorIs checks protocol identity without relying on diagnostic strings.
func mustErrorIs(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error=%v want %v", err, want)
	}
}

// analyze admits a fixture through the public facade and fails the owning test on error.
func analyze(t testing.TB, b, a []orderbook.Level, k int) *orderbook.SnapshotResult {
	t.Helper()
	r, e := orderbook.Analyze(context.Background(), b, a, k)
	if e != nil || r == nil {
		t.Fatalf("Analyze: %v", e)
	}
	return r
}

// metrics reads a fresh public summary and requires successful admission.
func metrics(t testing.TB, r *orderbook.SnapshotResult) orderbook.Metrics {
	t.Helper()
	m, e := r.Metrics()
	if e != nil {
		t.Fatal(e)
	}
	return m
}

// rat compares exact canonical rational text for fixed published vectors.
func rat(t *testing.T, r *big.Rat, s string) {
	t.Helper()
	if r == nil || r.RatString() != s {
		t.Fatalf("rat=%v want %s", r, s)
	}
}

// cross verifies exact equality without machine-width or floating-point conversion.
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
	cancel      context.CancelFunc
}

// newCounting supplies a real cancellable context and registers cleanup with the owner.
// Its counter is single-owner; it is never shared between concurrent Analyze calls.
func newCounting(t testing.TB, stop int) *counting {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return &counting{Context: ctx, stop: stop, cancel: cancel}
}

// Err triggers the real context cancellation at a fixed logical poll, not wall time.
// Done and Err retain the underlying context contract after cancellation.
func (c *counting) Err() error {
	c.calls++
	if c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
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

// mustEqualMetrics compares values rather than pointer identity; all rationals must exist.
// It deliberately keeps numeric and scalar metadata comparisons separate.
func mustEqualMetrics(t testing.TB, got, want orderbook.Metrics) {
	t.Helper()
	if got.Mid == nil || got.WeightedMid == nil || got.Imbalance == nil ||
		want.Mid == nil || want.WeightedMid == nil || want.Imbalance == nil {
		t.Fatal("missing rational in successful metrics")
	}
	if got.Mid.Cmp(want.Mid) != 0 || got.WeightedMid.Cmp(want.WeightedMid) != 0 || got.Imbalance.Cmp(want.Imbalance) != 0 {
		t.Fatalf("rational mismatch: got %+v want %+v", got, want)
	}
	// Strip only local pointer fields; compare every scalar field by value.
	got.Mid, got.WeightedMid, got.Imbalance = nil, nil, nil
	want.Mid, want.WeightedMid, want.Imbalance = nil, nil, nil
	if got != want {
		t.Fatalf("metadata mismatch: got %+v want %+v", got, want)
	}
}

// mustReject asserts atomic Analyze failure and preserves the required category.
// nolint:revive
func mustReject(t *testing.T, ctx context.Context, bids, asks []orderbook.Level, depth int, want error) {
	t.Helper()
	r, err := orderbook.Analyze(ctx, bids, asks, depth)
	mustErrorIs(t, err, want)
	if r != nil {
		t.Fatalf("partial snapshot: %v", r)
	}
}
