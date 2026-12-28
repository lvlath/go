// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test protects public policy facades and exact evidence ownership.
// The tests compare actual fields and errors.Is, not internal helpers or reflection.
package impact_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"math/rand"
	"testing"
	"time"

	"github.com/lvlath/go/market/impact"
)

// TestFacadesAndNilability proves the wrapper law on successful and rejected calls.
// It also checks typed nil without importing an unrelated graph package.
func TestFacadesAndNilability(t *testing.T) {
	ctx := context.Background()
	o, f, p := fixture()
	var nilResult *impact.Result
	var structural interface{ IsNil() bool } = nilResult
	if !structural.IsNil() || (&impact.Result{}).IsNil() {
		t.Fatal("pointer nilability is not readiness")
	}
	want := measure(t, o, f, p)
	if want.IsNil() {
		t.Fatal("successful result is nil")
	}
	got, err := impact.MeasureAt(ctx, o, f, impact.Options{HorizonNS: p.HorizonNS, MaxAgeNS: p.MaxAgeNS, CutNS: -1}, p.CutNS)
	if err != nil {
		t.Fatal(err)
	}
	equalResult(t, got, want)
	got, err = impact.MeasureExact(ctx, o, f, p.HorizonNS, p.CutNS)
	if err != nil {
		t.Fatal(err)
	}
	p.MaxAgeNS = 0
	equalResult(t, got, measure(t, o, f, p))
	// Lowering a cut does not truncate future confirmations or clear premature marks.
	for _, tc := range []struct {
		cut   int64
		fills []impact.Fill
		want  error
	}{
		{10, f, impact.ErrClock}, {20, f[:1], impact.ErrQuote}, {-1, f, impact.ErrOptions},
	} {
		got, err = impact.MeasureAt(ctx, o, tc.fills, p, tc.cut)
		if !got.IsNil() || !errors.Is(err, tc.want) {
			t.Fatalf("cut=%d got=%v err=%v want=%v", tc.cut, got, err, tc.want)
		}
	}
	f[0].Mark.EventNS--
	got, err = impact.MeasureExact(ctx, o, f, p.HorizonNS, p.CutNS)
	if !got.IsNil() || !errors.Is(err, impact.ErrClock) {
		t.Fatal(got, err)
	}
	got, err = impact.MeasureExact(nil, o, nil, -1, -1)
	if !got.IsNil() || !errors.Is(err, impact.ErrNilContext) {
		t.Fatal(got, err)
	}
}

// TestAdmissionPrecedence pins deliberately conflicting faults instead of isolated branches.
// The first source index wins even if a later row has a higher-priority field defect.
func TestAdmissionPrecedence(t *testing.T) {
	cases := []struct {
		name string
		edit func(*impact.Order, *[]impact.Fill, *impact.Options)
		want error
	}{
		{"options_before_order", func(o *impact.Order, _ *[]impact.Fill, p *impact.Options) { o.Side = 0; p.HorizonNS = 0 }, impact.ErrOptions},
		{"order_before_decision", func(o *impact.Order, _ *[]impact.Fill, _ *impact.Options) { o.Side = 0; o.DecisionNS = -1 }, impact.ErrOrder},
		{"reference_clock_before_price_and_nil", func(o *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			o.Reference.EventNS = -1
			o.Reference.BidTick = 0
			*f = nil
		}, impact.ErrClock},
		{"reference_price_before_limit", func(o *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			o.Reference.AskTick = 0
			*f = make([]impact.Fill, impact.MaxFills+1)
		}, impact.ErrQuote},
		{"sequence_before_clock", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].Sequence = 0; (*f)[0].EventNS = -1 }, impact.ErrSequence},
		{"clock_before_fill", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) { (*f)[0].AvailableNS = 10; (*f)[0].Lots = 0 }, impact.ErrClock},
		{"fill_before_overfill", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			(*f)[0].PriceTick = 0
			(*f)[0].Lots = math.MaxUint64
		}, impact.ErrFill},
		{"overfill_before_overflow", func(_ *impact.Order, f *[]impact.Fill, p *impact.Options) {
			p.CutNS = math.MaxInt64
			(*f)[0].EventNS = math.MaxInt64
			(*f)[0].AvailableNS = math.MaxInt64
			(*f)[0].Lots = math.MaxUint64
		}, impact.ErrOverfill},
		{"overflow_before_mark", func(_ *impact.Order, f *[]impact.Fill, p *impact.Options) {
			p.CutNS = math.MaxInt64
			(*f)[0].EventNS = math.MaxInt64
			(*f)[0].AvailableNS = math.MaxInt64
			(*f)[0].HasMark = false
		}, impact.ErrOverflow},
		{"mark_presence_before_clocks", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			(*f)[3].HasMark = true
			(*f)[3].Mark.EventNS = -1
		}, impact.ErrQuote},
		{"mark_clock_before_price", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			(*f)[0].Mark.EventNS = 18
			(*f)[0].Mark.BidTick = 0
		}, impact.ErrClock},
		{"first_row_before_later_sequence", func(_ *impact.Order, f *[]impact.Fill, _ *impact.Options) {
			(*f)[0].PriceTick = 0
			(*f)[1].Sequence = 0
		}, impact.ErrFill},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o, f, p := fixture()
			tc.edit(&o, &f, &p)
			r, err := impact.Measure(context.Background(), o, f, p)
			if !r.IsNil() || !errors.Is(err, tc.want) {
				t.Fatalf("got=%v err=%v want=%v", r, err, tc.want)
			}
		})
	}
}

// TestClockAndWideBoundaries checks inclusive deadlines and the largest representable due.
// It proves that arithmetic admission never mistakes a wide price for horizon overflow.
func TestClockAndWideBoundaries(t *testing.T) {
	ctx := context.Background()
	o := impact.Order{Side: impact.Sell, Lots: 2, DecisionNS: math.MaxInt64 - 3, Reference: quote(math.MaxInt64-3, math.MaxInt64-2, math.MaxInt64)}
	f := []impact.Fill{{Sequence: math.MaxUint64, EventNS: math.MaxInt64 - 1, AvailableNS: math.MaxInt64, PriceTick: 1, Lots: 2, HasMark: true, Mark: quote(math.MaxInt64, 1, 2)}}
	p := impact.Options{HorizonNS: 1, CutNS: math.MaxInt64}
	r := measure(t, o, f, p)
	if r.Rows[0].DueNS != math.MaxInt64 || r.Rows[0].Status != impact.Matched {
		t.Fatal(r.Rows[0])
	}
	equalRat(t, r.CostAll, "9223372036854775805")
	equalRat(t, r.MarkoutMatched, "-1/2")
	p.HorizonNS++
	if r, err := impact.Measure(ctx, o, f, p); !r.IsNil() || !errors.Is(err, impact.ErrOverflow) {
		t.Fatal(r, err)
	}
	// Quote event/availability inequalities are independently necessary.
	for _, edit := range []func(*impact.Quote){func(q *impact.Quote) { q.EventNS = -1 }, func(q *impact.Quote) { q.AvailableNS = q.EventNS - 1 }, func(q *impact.Quote) { q.EventNS--; q.AvailableNS-- }} {
		o, f, p := fixture()
		p.MaxAgeNS = 0
		edit(&f[0].Mark)
		if r, err := impact.Measure(ctx, o, f, p); !r.IsNil() || !errors.Is(err, impact.ErrClock) {
			t.Fatal(r, err)
		}
	}
	// An expired deadline is deterministic and precedes bad options and nil input.
	deadline, cancel := context.WithDeadline(ctx, time.Unix(0, 0))
	defer cancel()
	if r, err := impact.Measure(deadline, impact.Order{}, nil, impact.Options{}); !r.IsNil() || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(r, err)
	}
}

// TestRationalOwnershipAcrossPopulations catches both row-to-row and row-to-total aliasing.
// Defined zeros and caller-enlarged numbers must also be cloned independently.
func TestRationalOwnershipAcrossPopulations(t *testing.T) {
	o, f, p := fixture()
	r := measure(t, o, f, p)
	original := measure(t, o, f, p)
	seen := make(map[*big.Rat]bool)
	check := func(v *big.Rat) {
		if v == nil {
			return
		}
		if seen[v] {
			t.Fatal("shared rational pointer")
		}
		seen[v] = true
	}
	for _, v := range []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched} {
		check(v)
	}
	for i, row := range r.Rows {
		for _, v := range []*big.Rat{row.Cost, row.Move, row.Markout} {
			check(v)
		}
		clone, err := r.At(i)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range []*big.Rat{clone.Cost, clone.Move, clone.Markout} {
			check(v)
			if v != nil {
				v.SetInt64(-999)
			}
		}
	}
	equalResult(t, r, original)
	// Mutating one published number does not affect any other report or row.
	r.Rows[0].Cost.SetInt(new(big.Int).Lsh(big.NewInt(1), 300))
	copyRow, err := r.At(0)
	if err != nil {
		t.Fatal(err)
	}
	copyRow.Cost.SetInt64(0)
	if r.Rows[0].Cost.Num().BitLen() != 301 {
		t.Fatal("large copy aliased")
	}
	equalRat(t, r.CostAll, "7/5")
	equalRat(t, original.Rows[0].Cost, "1")
	// Public zero-value receiver is non-nil but has no admissible index.
	zero := &impact.Result{}
	if row, err := zero.At(0); row != (impact.Row{}) || !errors.Is(err, impact.ErrIndex) {
		t.Fatal(row, err)
	}
}

// TestRandomizedUnitLotOracle uses bounded deterministic ledgers across all status populations.
// It tests real half ticks, mixed signs, nonmonotone events, varied lot weights and empty input.
func TestRandomizedUnitLotOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(714))
	for trial := 0; trial < 200; trial++ {
		o := impact.Order{Side: impact.Side(1 + rng.Intn(2)), Lots: 200, Reference: quote(0, 100, 103)}
		p := impact.Options{HorizonNS: 10, MaxAgeNS: 2, CutNS: 30}
		f := make([]impact.Fill, rng.Intn(25))
		for i := range f {
			e := int64(rng.Intn(31))
			f[i] = impact.Fill{Sequence: uint64(2*i + 3), EventNS: e, AvailableNS: 30, PriceTick: int64(95 + rng.Intn(15)), Lots: uint64(1 + rng.Intn(5))}
			if e+p.HorizonNS <= p.CutNS && rng.Intn(3) != 0 {
				due := e + p.HorizonNS
				bid := int64(95 + rng.Intn(15))
				f[i].HasMark = true
				f[i].Mark = impact.Quote{EventNS: due - int64(rng.Intn(3)), AvailableNS: due, BidTick: bid, AskTick: bid + int64(1+rng.Intn(4))}
			}
		}
		r := measure(t, o, f, p)
		checkOracle(t, o, f, p, r)
	}
}

// FuzzMeasureSmallLedger keeps fuzz work bounded while exercising valid and malformed rows.
// Each valid input is compared to the independent unit-lot oracle; failures publish nil.
func FuzzMeasureSmallLedger(f *testing.F) {
	f.Add([]byte{0, 1, 2, 3, 4, 5, 6, 7})
	f.Add([]byte{})
	f.Add([]byte{255, 254, 253})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 32 {
			return
		}
		o := impact.Order{Side: impact.Buy, Lots: 128, Reference: quote(0, 100, 101)}
		p := impact.Options{HorizonNS: 10, MaxAgeNS: 1, CutNS: 20}
		fills := make([]impact.Fill, len(data))
		bad := -1
		for i, x := range data {
			e := int64(x % 21)
			fills[i] = impact.Fill{Sequence: uint64(i + 1), EventNS: e, AvailableNS: 20, PriceTick: 90 + int64(x%23), Lots: uint64(1 + x%4)}
			if e <= 10 && x%2 == 0 {
				fills[i].HasMark = true
				fills[i].Mark = quote(e+10, 98, 101)
			}
			if x == 255 && bad < 0 {
				bad = i
				fills[i].PriceTick = 0
			}
		}
		r, err := impact.Measure(context.Background(), o, fills, p)
		if bad >= 0 {
			if !r.IsNil() || !errors.Is(err, impact.ErrFill) {
				t.Fatal(r, err)
			}
			return
		}
		if err != nil {
			t.Fatal(err)
		}
		checkOracle(t, o, fills, p, r)
	})
}
