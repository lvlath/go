// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test verifies public exact attribution contracts.
// Independent witnesses and workload data avoid implementation-dependent assertions.
package impact_test

import (
	"context"
	"math/big"
	"testing"
	"time"

	"github.com/lvlath/go/market/impact"
)

// quote builds a scalar exact-time witness for fixed test clocks.
func quote(t, b, a int64) impact.Quote {
	return impact.Quote{EventNS: t, AvailableNS: t, BidTick: b, AskTick: a}
}

// fixture returns a fresh golden ledger with matched, missing and pending lots.
func fixture() (impact.Order, []impact.Fill, impact.Options) {
	return impact.Order{Side: impact.Buy, Lots: 6, DecisionNS: 10, Reference: quote(10, 99, 101)}, []impact.Fill{
		{Sequence: 1, EventNS: 11, AvailableNS: 12, PriceTick: 101, Lots: 2, HasMark: true, Mark: quote(21, 102, 104)},
		{Sequence: 2, EventNS: 15, AvailableNS: 16, PriceTick: 99, Lots: 1, HasMark: true, Mark: quote(25, 97, 99)},
		{Sequence: 3, EventNS: 18, AvailableNS: 19, PriceTick: 102, Lots: 1},
		{Sequence: 4, EventNS: 22, AvailableNS: 23, PriceTick: 104, Lots: 1},
	}, impact.Options{HorizonNS: 10, MaxAgeNS: 2, CutNS: 30}
}

// measure fails at the calling test if canonical admission does not succeed.
func measure(t *testing.T, o impact.Order, f []impact.Fill, p impact.Options) *impact.Result {
	t.Helper()
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		t.Fatal(e)
	}
	return r
}

// equalRat compares reduced exact text while keeping the nil state explicit.
func equalRat(t *testing.T, r *big.Rat, w string) {
	t.Helper()
	if w == "nil" {
		if r != nil {
			t.Fatalf("want nil, got %v", r)
		}
		return
	}
	if r == nil || r.RatString() != w {
		t.Fatalf("got %v want %s", r, w)
	}
}

// oracle expands bounded quantities one lot at a time, using rational prices directly.
func oracle(o impact.Order, f []impact.Fill) [4]*big.Rat {
	mid := func(q impact.Quote) *big.Rat {
		return new(big.Rat).Quo(new(big.Rat).Add(big.NewRat(q.BidTick, 1), big.NewRat(q.AskTick, 1)), big.NewRat(2, 1))
	}
	ref := mid(o.Reference)
	var sums [4]big.Rat
	var counts [4]int64
	for _, v := range f {
		p := big.NewRat(v.PriceTick, 1)
		c := new(big.Rat).Sub(p, ref)
		if o.Side == impact.Sell {
			c.Neg(c)
		}
		for j := uint64(0); j < v.Lots; j++ {
			sums[0].Add(&sums[0], c)
			counts[0]++
			if v.HasMark {
				m := new(big.Rat).Sub(mid(v.Mark), ref)
				k := new(big.Rat).Sub(mid(v.Mark), p)
				if o.Side == impact.Sell {
					m.Neg(m)
					k.Neg(k)
				}
				for i, x := range []*big.Rat{c, m, k} {
					sums[i+1].Add(&sums[i+1], x)
					counts[i+1]++
				}
			}
		}
	}
	var result [4]*big.Rat
	for i, n := range counts {
		if n > 0 {
			result[i] = new(big.Rat).Quo(&sums[i], big.NewRat(n, 1))
		}
	}
	return result
}

// many creates a deterministic workload with all, alternating or no horizon witnesses.
// Each row has one lot; the requested residual remains positive.
func many(n int, mode int) (impact.Order, []impact.Fill, impact.Options) {
	o := impact.Order{Side: impact.Buy, Lots: uint64(n) + 1, Reference: quote(0, 99, 101)}
	p := impact.Options{HorizonNS: 10, CutNS: int64(n) + 20}
	f := make([]impact.Fill, n)
	for i := range f {
		e := int64(i + 1)
		f[i] = impact.Fill{Sequence: uint64(i + 1), EventNS: e, AvailableNS: e, PriceTick: 101, Lots: 1}
		if mode == 0 || mode == 1 && i%2 == 0 {
			f[i].HasMark = true
			f[i].Mark = quote(e+10, 102, 104)
		}
	}
	return o, f, p
}

// equalResult compares every published field without reflection or pointer identity.
// It deliberately checks nil before Cmp so undefined and exact zero remain distinct.
func equalResult(t *testing.T, got, want *impact.Result) {
	t.Helper()
	if got.IsNil() || want.IsNil() {
		t.Fatalf("unexpected nil results: got=%v want=%v", got.IsNil(), want.IsNil())
	}
	if got.FilledLots != want.FilledLots || got.RemainingLots != want.RemainingLots || got.MatchedLots != want.MatchedLots || got.PendingLots != want.PendingLots || got.MissingLots != want.MissingLots || len(got.Rows) != len(want.Rows) || (got.Rows == nil) != (want.Rows == nil) {
		t.Fatalf("volume or shape mismatch: got=%+v want=%+v", got, want)
	}
	for i, pair := range [][2]*big.Rat{{got.CostAll, want.CostAll}, {got.CostMatched, want.CostMatched}, {got.MoveMatched, want.MoveMatched}, {got.MarkoutMatched, want.MarkoutMatched}} {
		if !sameRat(pair[0], pair[1]) {
			t.Fatalf("aggregate %d: got=%v want=%v", i, pair[0], pair[1])
		}
	}
	for i, row := range got.Rows {
		other := want.Rows[i]
		if row.Index != other.Index || row.Sequence != other.Sequence || row.Lots != other.Lots || row.DueNS != other.DueNS || row.Status != other.Status || !sameRat(row.Cost, other.Cost) || !sameRat(row.Move, other.Move) || !sameRat(row.Markout, other.Markout) {
			t.Fatalf("row %d: got=%+v want=%+v", i, row, other)
		}
	}
}

// sameRat implements exact optional-number equality without conflating nil and zero.
func sameRat(a, b *big.Rat) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.Cmp(b) == 0
}

// checkOracle validates each scalar, population and row against direct rational arithmetic.
// Its unit-lot expansion is deliberately restricted to small admitted fixtures.
func checkOracle(t *testing.T, order impact.Order, fills []impact.Fill, opts impact.Options, r *impact.Result) {
	t.Helper()
	want := oracle(order, fills)
	for i, value := range []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched} {
		if !sameRat(value, want[i]) {
			t.Fatalf("aggregate %d got=%v want=%v", i, value, want[i])
		}
	}
	var filled, pending, missing, matched uint64
	if len(r.Rows) != len(fills) {
		t.Fatalf("row count: %d != %d", len(r.Rows), len(fills))
	}
	for i, f := range fills {
		filled += f.Lots
		row, err := r.At(i)
		if err != nil {
			t.Fatal(err)
		}
		due := f.EventNS + opts.HorizonNS
		status := impact.Missing
		switch {
		case due > opts.CutNS:
			status = impact.Pending
			pending += f.Lots
		case f.HasMark:
			status = impact.Matched
			matched += f.Lots
		default:
			missing += f.Lots
		}
		// A single-lot calculation gives direct per-lot expectations independent of quantity.
		f.Lots = 1
		one := oracle(order, []impact.Fill{f})
		if row.Index != i || row.Sequence != f.Sequence || row.Lots != fills[i].Lots || row.DueNS != due || row.Status != status || !sameRat(row.Cost, one[0]) || !sameRat(row.Move, one[2]) || !sameRat(row.Markout, one[3]) {
			t.Fatalf("row %d disagrees with independent witness: %+v", i, row)
		}
		if row.Status == impact.Matched && new(big.Rat).Add(row.Cost, row.Markout).Cmp(row.Move) != 0 {
			t.Fatalf("row %d attribution identity failed", i)
		}
	}
	if r.FilledLots != filled || r.RemainingLots != order.Lots-filled || r.MatchedLots != matched || r.MissingLots != missing || r.PendingLots != pending {
		t.Fatalf("volume mismatch: %+v", r)
	}
	if matched > 0 && new(big.Rat).Add(r.CostMatched, r.MarkoutMatched).Cmp(r.MoveMatched) != 0 {
		t.Fatal("matched attribution identity failed")
	}
}

// scenarioPart describes explicitly engineered execution and horizon evidence in ms/tick offsets.
// It is a compact fixture record, never a reconstructed or exchange-certified execution.
type scenarioPart struct {
	eventMS, availableMS, priceOffset int64
	lots                              uint64
	hasMark                           bool
	bidOffset, askOffset              int64
}

// scenarioLedger converts the small literal test records to the public integer nanosecond grid.
// It preserves input order and uses zero Quote for absent marks; no future selection is performed.
func scenarioLedger(base, horizonMS int64, records []scenarioPart) []impact.Fill {
	const nsPerMS = int64(time.Millisecond)
	fills := make([]impact.Fill, len(records))
	for i, v := range records {
		fills[i] = impact.Fill{Sequence: uint64(i + 1), EventNS: v.eventMS * nsPerMS, AvailableNS: v.availableMS * nsPerMS, PriceTick: base + v.priceOffset, Lots: v.lots, HasMark: v.hasMark}
		if v.hasMark {
			fills[i].Mark = quote((v.eventMS+horizonMS)*nsPerMS, base+v.bidOffset, base+v.askOffset)
		}
	}
	return fills
}
