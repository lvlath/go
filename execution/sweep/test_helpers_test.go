// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep_test verifies the public contract against independent witnesses.
// AI-Hints: never use the production walk or its quotient decomposition as an oracle.
package sweep_test

import (
	"context"
	"errors"
	"math/big"
	"slices"
	"testing"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/orderbook"
)

// level constructs a scalar test fixture without changing its price or quantity.
func level(p int64, q uint64) orderbook.Level {
	return orderbook.Level{PriceTick: p, VolumeLots: q}
}

// book admits a real snapshot, deliberately keeping feature depth at one.
func book(t testing.TB, bids, asks []orderbook.Level) *orderbook.SnapshotResult {
	t.Helper()
	b, err := orderbook.Analyze(context.Background(), bids, asks, 1)
	if err != nil {
		t.Fatalf("fixture admission: %v", err)
	}
	return b
}

// compute fails the owning test or benchmark on any unexpected computation error.
func compute(t testing.TB, b *orderbook.SnapshotResult, q sweep.Request) *sweep.Result {
	t.Helper()
	r, err := sweep.Compute(context.Background(), b, q)
	if err != nil || r == nil {
		t.Fatalf("Compute(%+v): result=%v error=%v", q, r, err)
	}
	return r
}

// mustErrorIs checks the protocol category, never the diagnostic message.
func mustErrorIs(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error=%v; want errors.Is(..., %v)", got, want)
	}
}

// isNilLike covers only the concrete nullable types used in this test suite.
// It does not infer the nilability of arbitrary interface implementations.
func isNilLike(value any) bool {
	switch v := value.(type) {
	case nil:
		return true
	case *sweep.Result:
		return v.IsNil()
	case *orderbook.SnapshotResult:
		return v.IsNil()
	case *big.Int:
		return v == nil
	case *big.Rat:
		return v == nil
	case []sweep.Part:
		return v == nil
	default:
		return false
	}
}

// mustNilState distinguishes typed nil, defined zero and populated outputs.
func mustNilState(t testing.TB, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op+" nil state")
}

// mustEqualBool reports the named contract predicate and both values.
func mustEqualBool(t testing.TB, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt compares exact rank/count metadata without tolerance.
func mustEqualInt(t testing.TB, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString compares canonical text only for numbers or stable identifiers.
func mustEqualString(t testing.TB, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// witness independently reconstructs every positive part and all exact totals.
// Unlike the production word accumulator, this oracle uses arbitrary-width
// multiplication and division directly. It also checks the structural protocol.
func witness(t testing.TB, r *sweep.Result, q sweep.Request, levels []orderbook.Level) {
	t.Helper()
	mustNilState(t, r, false, "successful result")
	mustNilState(t, r.Notional, false, "nominal")
	if r.Checked < 1 || r.Checked > len(levels) || cap(r.Parts) != len(r.Parts) {
		t.Fatalf("invalid witness extent: checked=%d levels=%d len=%d cap=%d", r.Checked, len(levels), len(r.Parts), cap(r.Parts))
	}
	var n, product, capacity, rate, radix big.Int
	rate.SetUint64(uint64(q.ParticipationBPS))
	radix.SetInt64(10000) // Independent mathematical denominator, not an implementation helper.
	var lots uint64
	prev := -1
	for i, p := range r.Parts {
		// A compact witness must still identify the original checked rank.
		if p.Rank <= prev || p.Rank >= len(levels) || p.Rank >= r.Checked || p.TakenLots == 0 {
			t.Fatalf("invalid part at position %d: %+v", i, p)
		}
		prev = p.Rank
		l := levels[p.Rank]
		capacity.SetUint64(l.VolumeLots)
		capacity.Mul(&capacity, &rate)
		capacity.Quo(&capacity, &radix)
		if p.PriceTick != l.PriceTick || p.AvailableLots != capacity.Uint64() || p.TakenLots > p.AvailableLots || p.TakenLots > q.Lots-lots {
			t.Fatalf("capacity violation at position %d: part=%+v level=%+v request=%+v", i, p, l, q)
		}
		if q.UseLimit && ((q.Side == sweep.Buy && p.PriceTick > q.LimitTick) || (q.Side == sweep.Sell && p.PriceTick < q.LimitTick)) {
			t.Fatalf("price violation: %+v request=%+v", p, q)
		}
		lots += p.TakenLots // The previous guard proves this addition fits.
		product.SetUint64(p.TakenLots)
		product.Mul(&product, big.NewInt(p.PriceTick))
		n.Add(&n, &product)
	}
	if r.Requested != q.Lots || r.Taken != lots || r.Remaining != q.Lots-lots || n.Cmp(r.Notional) != 0 || r.Notional.BitLen() > 127 {
		t.Fatalf("bad totals: requested=%d taken=%d remaining=%d notional=%s; reconstructed lots=%d nominal=%s", r.Requested, r.Taken, r.Remaining, r.Notional, lots, &n)
	}
	if q.UseBudget && n.Cmp(new(big.Int).SetUint64(q.BudgetTickLots)) > 0 {
		t.Fatalf("budget violation: %s > %d", &n, q.BudgetTickLots)
	}
	mustEqualBool(t, r.Stop == sweep.Filled, r.Remaining == 0, "Filled iff no remainder")
	switch r.Stop {
	case sweep.Filled:
	case sweep.PriceLimit:
		mustEqualBool(t, q.UseLimit, true, "price stop requires enabled limit")
	case sweep.BudgetLimit:
		mustEqualBool(t, q.UseBudget, true, "budget stop requires enabled budget")
	case sweep.EndOfBook:
		mustEqualInt(t, r.Checked, len(levels), "end-of-book checked extent")
	default:
		t.Fatalf("invalid successful stop: %d", r.Stop)
	}
	mustNilState(t, r.Parts, lots == 0, "parts")
	mustNilState(t, r.VWAP, lots == 0, "VWAP")
	mustNilState(t, r.CostFromBest, lots == 0, "CostFromBest")
	if lots == 0 {
		return
	}
	v := new(big.Rat).SetFrac(&n, new(big.Int).SetUint64(lots))
	c := new(big.Rat).Sub(v, new(big.Rat).SetInt64(levels[0].PriceTick))
	if q.Side == sweep.Sell {
		c.Neg(c)
	}
	if r.VWAP.Cmp(v) != 0 || r.CostFromBest.Cmp(c) != 0 || c.Sign() < 0 {
		t.Fatalf("rational mismatch: VWAP=%s want %s; cost=%s want %s", r.VWAP, v, r.CostFromBest, c)
	}
}

// oracleResult carries the optimal bounded allocation in original coordinates.
type oracleResult struct {
	taken, nominal uint64
	perRank        []uint64
}

// oracle enumerates all feasible allocations, not just prefixes. It is limited
// to the small fixtures in the exhaustive and fuzz tests, where all products
// and sums are far below uint64 limits. Its lexicographic objective is maximum
// quantity followed by minimum purchase cost or maximum sale proceeds.
func oracle(q sweep.Request, levels []orderbook.Level) oracleResult {
	best := oracleResult{perRank: make([]uint64, len(levels))}
	choice := make([]uint64, len(levels))
	var visit func(int, uint64, uint64)
	visit = func(i int, lots, value uint64) {
		if i == len(levels) {
			betterCost := (q.Side == sweep.Buy && value < best.nominal) || (q.Side == sweep.Sell && value > best.nominal)
			if lots > best.taken || (lots == best.taken && betterCost) {
				best.taken, best.nominal = lots, value
				copy(best.perRank, choice)
			}
			return
		}
		l := levels[i]
		// This direct product is safe only because the oracle's input is tiny.
		a := l.VolumeLots * uint64(q.ParticipationBPS) / 10000
		if q.UseLimit && ((q.Side == sweep.Buy && l.PriceTick > q.LimitTick) || (q.Side == sweep.Sell && l.PriceTick < q.LimitTick)) {
			a = 0
		}
		for x := uint64(0); x <= a && x <= q.Lots-lots; x++ {
			choice[i] = x
			n := value + x*uint64(l.PriceTick)
			if !q.UseBudget || n <= q.BudgetTickLots {
				visit(i+1, lots+x, n)
			}
		}
	}
	visit(0, 0, 0)
	return best
}

// checkOracle compares the unique best allocation as well as exact nominal.
func checkOracle(t *testing.T, b *orderbook.SnapshotResult, q sweep.Request, levels []orderbook.Level) {
	t.Helper()
	r := compute(t, b, q)
	witness(t, r, q, levels)
	want := oracle(q, levels)
	if r.Taken != want.taken || r.Notional.Uint64() != want.nominal {
		t.Fatalf("oracle mismatch: request=%+v got lots=%d nominal=%s want lots=%d nominal=%d", q, r.Taken, r.Notional, want.taken, want.nominal)
	}
	// A feasible allocation with optimal quantity and strict prices has a unique
	// best-price prefix; verify every rank rather than only its aggregate value.
	pos := 0
	for rank, quantity := range want.perRank {
		if quantity == 0 {
			continue
		}
		if pos >= len(r.Parts) || r.Parts[pos].Rank != rank || r.Parts[pos].TakenLots != quantity {
			t.Fatalf("oracle allocation mismatch: request=%+v rank=%d lots=%d parts=%+v", q, rank, quantity, r.Parts)
		}
		pos++
	}
	mustEqualInt(t, len(r.Parts), pos, "oracle part count")
	// The optimal vector determines the first binding boundary independently.
	stop, checked := oracleBoundary(q, levels, want)
	if r.Stop != stop || r.Checked != checked {
		t.Fatalf("boundary mismatch: request=%+v levels=%+v got stop=%d checked=%d want stop=%d checked=%d", q, levels, r.Stop, r.Checked, stop, checked)
	}
}

// oracleBoundary reconstructs the first binding rank from an already optimal
// allocation. It never chooses a quantity or calls the production traversal.
// The small-book oracle bounds every product and prefix below uint64 capacity.
// A fully satisfied target fixes the final checked rank independently of any
// tail; otherwise identify the earliest infeasible price or next whole lot.
func oracleBoundary(q sweep.Request, levels []orderbook.Level, optimal oracleResult) (sweep.Stop, int) {
	// Full completion ends exactly at the final strictly positive allocation.
	if optimal.taken == q.Lots {
		for rank := len(optimal.perRank) - 1; rank >= 0; rank-- {
			if optimal.perRank[rank] != 0 {
				return sweep.Filled, rank + 1
			}
		}
	}
	// Prefix cost comes from the independently optimized vector, not from min().
	var spent uint64
	for rank, l := range levels {
		checked := rank + 1
		// A strict price violation binds even on a zero-capacity level.
		if q.UseLimit && ((q.Side == sweep.Buy && l.PriceTick > q.LimitTick) || (q.Side == sweep.Sell && l.PriceTick < q.LimitTick)) {
			return sweep.PriceLimit, checked
		}
		price := uint64(l.PriceTick)
		// Test the first whole-lot affordability before adding this rank's allocation.
		if q.UseBudget && spent+price > q.BudgetTickLots {
			return sweep.BudgetLimit, checked
		}
		allocated := optimal.perRank[rank]
		spent += allocated * price
		// Only an unfinished positive allocation can terminate within the rank.
		capacity := l.VolumeLots * uint64(q.ParticipationBPS) / 10000
		if q.UseBudget && allocated > 0 && allocated < capacity && spent+price > q.BudgetTickLots {
			return sweep.BudgetLimit, checked
		}
	}
	// There is no imaginary rank after the last observed level.
	return sweep.EndOfBook, len(levels)
}

// sameWitness compares all public result facts without pointer identity or reflection.
func sameWitness(t *testing.T, a, b *sweep.Result) {
	t.Helper()
	if a.Requested != b.Requested || a.Taken != b.Taken || a.Remaining != b.Remaining || a.Stop != b.Stop || a.Checked != b.Checked || a.Notional.Cmp(b.Notional) != 0 || !slices.Equal(a.Parts, b.Parts) || (a.Parts == nil) != (b.Parts == nil) {
		t.Fatalf("witness mismatch: %+v vs %+v", a, b)
	}
	if (a.VWAP == nil) != (b.VWAP == nil) || (a.CostFromBest == nil) != (b.CostFromBest == nil) {
		t.Fatal("price presence mismatch")
	}
	if a.VWAP != nil && (a.VWAP.Cmp(b.VWAP) != 0 || a.CostFromBest.Cmp(b.CostFromBest) != 0) {
		t.Fatal("exact price mismatch")
	}
}

// pollingContext makes cancellation deterministic without time or scheduling.
type pollingContext struct {
	context.Context
	calls, at int
	cancel    context.CancelFunc
}

// Err triggers cancellation at a deterministic logical poll on this single caller.
// The embedded real context preserves sticky cancellation and Done semantics.
func (c *pollingContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}
