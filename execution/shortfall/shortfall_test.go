// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package shortfall_test

import (
	"context"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/execution/shortfall"
	"github.com/lvlath/go/market/impact"
)

func TestValidation(t *testing.T) {
	cases := []struct {
		name   string
		want   error
		change func(*impact.Order, *[]shortfall.Fill, *shortfall.Options)
	}{
		{"negative decision", shortfall.ErrOptions, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.DecisionNS = -1 }},
		{"zero horizon", shortfall.ErrOptions, func(o *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.EndNS = o.DecisionNS }},
		{"cut before decision", shortfall.ErrOptions, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.CutNS = 9 }},
		{"negative age", shortfall.ErrOptions, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.MaxAgeNS = -1 }},
		{"age equals horizon", shortfall.ErrOptions, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.MaxAgeNS = 10 }},
		{"zero scale", shortfall.ErrOptions, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.AtomsPerTickLot = 0 }},
		{"early complete even full", shortfall.ErrOptions, func(o *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { o.Lots = 6; x.CutNS = 19 }},
		{"resource before order", shortfall.ErrResource, func(o *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) {
			o.Lots = 0
			*f = make([]shortfall.Fill, impact.MaxFills+1)
		}},
		{"options before resource", shortfall.ErrOptions, func(_ *impact.Order, f *[]shortfall.Fill, x *shortfall.Options) {
			*f = make([]shortfall.Fill, impact.MaxFills+1)
			x.AtomsPerTickLot = 0
		}},
		{"side", shortfall.ErrOrder, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Side = 0 }},
		{"zero lots", shortfall.ErrOrder, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Lots = 0 }},
		{"reference negative event", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Reference.EventNS = -1 }},
		{"reference delivery before event", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Reference.AvailableNS = 9 }},
		{"reference late", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Reference.AvailableNS = 11 }},
		{"reference stale", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Reference.EventNS = 7 }},
		{"reference zero bid", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) { o.Reference.BidTick = 0 }},
		{"reference locked", shortfall.ErrQuote, func(o *impact.Order, _ *[]shortfall.Fill, _ *shortfall.Options) {
			o.Reference.AskTick = o.Reference.BidTick
		}},
		{"hidden end quote", shortfall.ErrQuote, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.HasEndQuote = false }},
		{"premature end quote", shortfall.ErrQuote, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.Complete = false; x.CutNS = 19 }},
		{"late end quote", shortfall.ErrQuote, func(_ *impact.Order, _ *[]shortfall.Fill, x *shortfall.Options) { x.EndQuote.AvailableNS = 21 }},
		{"zero sequence", shortfall.ErrSequence, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) {
			(*f)[0].Sequence = 0
			(*f)[0].Lots = 0
		}},
		{"duplicate sequence", shortfall.ErrSequence, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[1].Sequence = 1 }},
		{"regressing delivery", shortfall.ErrSequence, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[1].AvailableNS = 11 }},
		{"early execution", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[0].EventNS = 9 }},
		{"exclusive end", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) {
			(*f)[1].EventNS = 20
			(*f)[1].AvailableNS = 20
		}},
		{"delivery before event", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[0].AvailableNS = 10 }},
		{"delivery after cut", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[1].AvailableNS = 26 }},
		{"zero price", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[0].PriceTick = 0 }},
		{"zero fill", shortfall.ErrFill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[0].Lots = 0 }},
		{"overfill before fee", shortfall.ErrOverfill, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) {
			(*f)[1].Lots = math.MaxUint64
			(*f)[1].FeeKnown = false
		}},
		{"hidden fee", shortfall.ErrFee, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) { (*f)[0].FeeKnown = false }},
		{"first row wins", shortfall.ErrFee, func(_ *impact.Order, f *[]shortfall.Fill, _ *shortfall.Options) {
			(*f)[0].FeeKnown = false
			(*f)[1].Sequence = 0
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o, f, x := fixture()
			c.change(&o, &f, &x)
			r, e := shortfall.Measure(context.Background(), o, f, x)
			mustErrorIs(t, e, c.want)
			mustNilState(t, r, true, "atomic error")
		})
	}
	o, f, x := fixture()
	r, e := shortfall.Measure(nil, o, f, x)
	mustErrorIs(t, e, shortfall.ErrNilContext)
	mustNilState(t, r, true, "nil context")
}
func TestAttribution(t *testing.T) {
	for _, side := range []impact.Side{impact.Buy, impact.Sell} {
		o, f, x := fixture()
		o.Side = side
		r := measure(t, o, f, x)
		wantP, wantO, wantT := "20", "32", "54"
		if side == impact.Sell {
			wantP, wantO, wantT = "-20", "-32", "-50"
		}
		mustRat(t, r.PriceAtoms, wantP)
		mustRat(t, r.FeeAtoms, "2")
		mustRat(t, r.OpportunityAtoms, wantO)
		mustRat(t, r.TotalAtoms, wantT)
		if r.TotalAtoms.Cmp(portfolioOracle(o, f, x)) != 0 || r.KnownLots != 6 || r.ResidualLots != 4 || !r.ResidualKnown || r.Pending || r.Incomplete || r.MissingMark {
			t.Fatalf("bad attribution: %+v", r)
		}
	}
}
func TestMasks(t *testing.T) {
	for _, complete := range []bool{false, true} {
		for _, mark := range []bool{false, true} {
			for _, fee := range []bool{false, true} {
				for _, qty := range []uint64{6, 10} {
					o, f, x := fixture()
					o.Lots = qty
					x.Complete = complete
					x.HasEndQuote = mark
					if !mark {
						x.EndQuote = impact.Quote{}
					}
					if !fee {
						f[1].FeeKnown = false
						f[1].FeeAtoms = 0
					}
					r := measure(t, o, f, x)
					mustRat(t, r.PriceAtoms, "20")
					mustEqualBool(t, r.ResidualKnown, complete, "residual")
					mustEqualBool(t, r.Incomplete, !complete, "incomplete")
					mustEqualBool(t, r.MissingMark, complete && qty > 6 && !mark, "missing mark")
					mustNilState(t, r.FeeAtoms, !fee, "fee")
					wantMissing := uint64(0)
					if !fee {
						wantMissing = 2
					}
					if r.MissingFeeLots != wantMissing {
						t.Fatal("missing fee lots")
					}
					defined := complete && (qty == 6 || mark)
					mustNilState(t, r.OpportunityAtoms, !defined, "opportunity")
					mustNilState(t, r.TotalAtoms, !(defined && fee), "total")
					wantResidual := uint64(0)
					if complete {
						wantResidual = qty - 6
					}
					if r.ResidualLots != wantResidual {
						t.Fatal("residual payload")
					}
				}
			}
		}
	}
	o, _, x := fixture()
	r := measure(t, o, nil, x)
	mustRat(t, r.PriceAtoms, "0")
	mustRat(t, r.FeeAtoms, "0")
	mustRat(t, r.OpportunityAtoms, "80")
	mustRat(t, r.TotalAtoms, "80")
	x.Complete = false
	r = measure(t, o, []shortfall.Fill{}, x)
	mustRat(t, r.TotalAtoms, "unknown")
	mustRat(t, r.OpportunityAtoms, "unknown")
}
func TestHalfAtomOwnership(t *testing.T) {
	o, f, x := fixture()
	o.Lots = 1
	o.Reference.BidTick = 100
	o.Reference.AskTick = 101
	x.AtomsPerTickLot = 1
	x.HasEndQuote = false
	x.EndQuote = impact.Quote{}
	f = f[:1]
	f[0].Lots = 1
	f[0].FeeAtoms = 0
	for i := 0; i < 4; i++ {
		r := measure(t, o, f, x)
		s := measure(t, o, f, x)
		fields := []*big.Rat{r.PriceAtoms, r.FeeAtoms, r.OpportunityAtoms, r.TotalAtoms}
		want := []string{"1/2", "0", "0", "1/2"}
		for j, v := range fields {
			mustRat(t, v, want[j])
		}
		fields[i].SetInt64(999)
		for j, v := range fields {
			if i != j {
				mustRat(t, v, want[j])
			}
		}
		mustRat(t, s.TotalAtoms, "1/2")
		f[0].PriceTick = 102
		mustRat(t, s.PriceAtoms, "1/2")
		f[0].PriceTick = 101
	}
	var r *shortfall.Result
	mustEqualBool(t, r.IsNil(), true, "typed nil")
	mustEqualBool(t, (&shortfall.Result{}).IsNil(), false, "zero value")
}
func TestLateAndPrefix(t *testing.T) {
	o, f, x := fixture()
	f[0].EventNS = 15
	f[0].AvailableNS = 16
	f[1].EventNS = 11
	f[1].AvailableNS = 24
	x.Complete = false
	x.HasEndQuote = false
	x.EndQuote = impact.Quote{}
	x.CutNS = 19
	r := measure(t, o, f[:1], x)
	mustEqualBool(t, r.Pending, true, "pending")
	mustRat(t, r.PriceAtoms, "8")
	mustRat(t, r.TotalAtoms, "unknown")
	f[1].PriceTick = 104
	s := measure(t, o, f[:1], x)
	mustRat(t, s.PriceAtoms, "8")
	x.CutNS = 25
	f[1].FeeKnown = false
	f[1].FeeAtoms = 0
	r = measure(t, o, f, x)
	mustEqualBool(t, r.Pending, false, "elapsed")
	mustRat(t, r.FeeAtoms, "unknown")
	f[1].FeeKnown = true
	f[1].FeeAtoms = -1
	x.Complete = true
	x.HasEndQuote = true
	x.EndQuote = impact.Quote{EventNS: 18, AvailableNS: 20, BidTick: 103, AskTick: 105}
	r = measure(t, o, f, x)
	mustRat(t, r.TotalAtoms, "58")
}
func TestExtremeAndOracle(t *testing.T) {
	o, f, x := fixture()
	o.Lots = math.MaxUint64
	o.Reference.BidTick = math.MaxInt64 - 2
	o.Reference.AskTick = math.MaxInt64
	x.AtomsPerTickLot = math.MaxUint64
	x.EndQuote.BidTick = 1
	x.EndQuote.AskTick = 2
	f[0].Lots = math.MaxUint64 - 2
	f[0].PriceTick = 1
	f[0].FeeAtoms = math.MinInt64
	f[1].Lots = 1
	f[1].PriceTick = math.MaxInt64
	f[1].FeeAtoms = math.MaxInt64
	for _, side := range []impact.Side{impact.Buy, impact.Sell} {
		o.Side = side
		r := measure(t, o, f, x)
		if r.TotalAtoms.Cmp(portfolioOracle(o, f, x)) != 0 {
			t.Fatal("wide portfolio mismatch")
		}
		mustRat(t, r.FeeAtoms, "-1")
	}
	f[1].Lots = 3
	r, e := shortfall.Measure(context.Background(), o, f, x)
	mustErrorIs(t, e, shortfall.ErrOverfill)
	mustNilState(t, r, true, "overflow")
	for n := 1; n <= 128; n++ {
		o, f, x := ledger(n, n%2 == 0)
		if n%3 == 0 {
			o.Side = impact.Sell
		}
		r := measure(t, o, f, x)
		if r.TotalAtoms.Cmp(portfolioOracle(o, f, x)) != 0 {
			t.Fatalf("oracle n=%d", n)
		}
	}
	o, f, x = ledger(impact.MaxFills, true)
	r = measure(t, o, f, x)
	if r.KnownLots != uint64(impact.MaxFills) {
		t.Fatal("max rows")
	}
}
func TestCancellation(t *testing.T) {
	o, f, x := ledger(257, true)
	for _, stop := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10} {
		c := &pollContext{Context: context.Background(), stop: stop, cause: context.Canceled}
		r, e := shortfall.Measure(c, o, f, x)
		mustErrorIs(t, e, context.Canceled)
		mustNilState(t, r, true, "cancellation")
		mustEqualInt(t, c.calls, stop, "poll index")
	}
	c := &pollContext{Context: context.Background(), stop: 11, cause: context.DeadlineExceeded}
	r, e := shortfall.Measure(c, o, f, x)
	if e != nil || r == nil {
		t.Fatalf("unexpected cancellation: %v", e)
	}
	mustEqualInt(t, c.calls, 10, "successful polls")
	c.stop = 1
	c.calls = 0
	r, e = shortfall.Measure(c, o, f, x)
	mustErrorIs(t, e, context.DeadlineExceeded)
	mustNilState(t, r, true, "deadline")
}

func TestWideFeeSum(t *testing.T) {
	o, f, x := fixture()
	for _, fee := range []int64{math.MinInt64, math.MaxInt64} {
		f[0].FeeAtoms = fee
		f[1].FeeAtoms = fee
		r := measure(t, o, f, x)
		want := new(big.Int).Mul(big.NewInt(fee), big.NewInt(2))
		mustRat(t, r.FeeAtoms, want.String())
		if r.TotalAtoms.Cmp(portfolioOracle(o, f, x)) != 0 {
			t.Fatal("wide fees")
		}
	}
}
func TestCanceledContext(t *testing.T) {
	o, f, x := fixture()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r, e := shortfall.Measure(ctx, o, f, x)
	mustErrorIs(t, e, context.Canceled)
	mustNilState(t, r, true, "canceled context")
}
