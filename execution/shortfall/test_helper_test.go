// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package shortfall_test

import (
	"context"
	"errors"
	"math/big"
	"testing"

	"github.com/lvlath/go/execution/shortfall"
	"github.com/lvlath/go/market/impact"
)

func fixture() (impact.Order, []shortfall.Fill, shortfall.Options) {
	return impact.Order{Side: impact.Buy, Lots: 10, DecisionNS: 10, Reference: impact.Quote{EventNS: 10, AvailableNS: 10, BidTick: 99, AskTick: 101}},
		[]shortfall.Fill{{Sequence: 1, EventNS: 11, AvailableNS: 12, PriceTick: 101, Lots: 4, FeeKnown: true, FeeAtoms: 3}, {Sequence: 2, EventNS: 13, AvailableNS: 14, PriceTick: 103, Lots: 2, FeeKnown: true, FeeAtoms: -1}},
		shortfall.Options{EndNS: 20, CutNS: 25, MaxAgeNS: 2, AtomsPerTickLot: 2, Complete: true, HasEndQuote: true, EndQuote: impact.Quote{EventNS: 20, AvailableNS: 20, BidTick: 103, AskTick: 105}}
}
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want %v", err, target)
	}
}
func isNilLike(v any) bool {
	switch x := v.(type) {
	case nil:
		return true
	case *shortfall.Result:
		return x.IsNil()
	case *big.Rat:
		return x == nil
	default:
		return false
	}
}
func mustNilState(t *testing.T, v any, want bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(v), want, op)
}
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: %v != %v", op, got, want)
	}
}
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: %d != %d", op, got, want)
	}
}
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: %s != %s", op, got, want)
	}
}
func ratText(r *big.Rat) string {
	if r == nil {
		return "unknown"
	}
	return r.RatString()
}
func mustRat(t *testing.T, r *big.Rat, want string) {
	t.Helper()
	mustEqualString(t, ratText(r), want, "cost")
}
func measure(t *testing.T, o impact.Order, f []shortfall.Fill, x shortfall.Options) *shortfall.Result {
	t.Helper()
	r, e := shortfall.Measure(context.Background(), o, f, x)
	if e != nil || r == nil {
		t.Fatalf("measure: %v", e)
	}
	return r
}
func uRat(x uint64) *big.Rat { return new(big.Rat).SetInt(new(big.Int).SetUint64(x)) }
func midpoint(q impact.Quote) *big.Rat {
	return new(big.Rat).Quo(new(big.Rat).Add(big.NewRat(q.BidTick, 1), big.NewRat(q.AskTick, 1)), big.NewRat(2, 1))
}

// portfolioOracle values the ideal and actual portfolios at one common terminal mark.
// It intentionally does not calculate residual lots or doubled atom numerators.
func portfolioOracle(o impact.Order, f []shortfall.Fill, x shortfall.Options) *big.Rat {
	d, h := midpoint(o.Reference), midpoint(x.EndQuote)
	scale := uRat(x.AtomsPerTickLot)
	if o.Side == impact.Sell {
		scale.Neg(scale)
	}
	ideal := new(big.Rat).Sub(h, d)
	ideal.Mul(ideal, uRat(o.Lots))
	ideal.Mul(ideal, scale)
	actual := new(big.Rat)
	for _, v := range f {
		term := new(big.Rat).Sub(h, big.NewRat(v.PriceTick, 1))
		term.Mul(term, uRat(v.Lots))
		term.Mul(term, scale)
		term.Sub(term, big.NewRat(v.FeeAtoms, 1))
		actual.Add(actual, term)
	}
	return ideal.Sub(ideal, actual)
}
func ledger(n int, half bool) (impact.Order, []shortfall.Fill, shortfall.Options) {
	o, _, x := fixture()
	o.Lots = uint64(n) + 3
	if half {
		o.Reference.AskTick++
	}
	f := make([]shortfall.Fill, n)
	for i := range f {
		f[i] = shortfall.Fill{Sequence: uint64(i) + 1, EventNS: 11, AvailableNS: 12, PriceTick: 101 + int64(i%5), Lots: 1, FeeKnown: true, FeeAtoms: int64(i%3) - 1}
	}
	return o, f, x
}

// pollContext deterministically cancels at an exact Err observation, without timers.
type pollContext struct {
	context.Context
	calls, stop int
	cause       error
}

func (c *pollContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		return c.cause
	}
	return nil
}
