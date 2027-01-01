//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-03: distinguish modeled depth, confirmed fills, eligible horizon marks,
// and settled integer-grid execution-cost samples. All observations below are
// engineered. A sweep is never promoted to an actual fill.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/tailrisk"
	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/cvd"
	"github.com/lvlath/go/market/impact"
	"github.com/lvlath/go/market/orderbook"
	"github.com/lvlath/go/market/volumeprofile"
	"github.com/lvlath/go/market/vwap"
	"github.com/lvlath/go/timeseries/asof"
)

const sec int64 = 1_000_000_000

type execution struct {
	price int64
	lots  uint64
	side  cvd.Side
}

func book(ctx context.Context) error {
	bids := []orderbook.Level{{PriceTick: 9999, VolumeLots: 12}, {PriceTick: 9998, VolumeLots: 20}}
	asks := []orderbook.Level{{PriceTick: 10001, VolumeLots: 7}, {PriceTick: 10002, VolumeLots: 11}, {PriceTick: 10005, VolumeLots: 30}}
	b, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		return err
	}
	m, err := b.Metrics()
	if err != nil {
		return err
	}
	if m.Mid.Cmp(big.NewRat(10000, 1)) != 0 || m.SpreadTicks != 2 {
		return fmt.Errorf("book midpoint/spread")
	}
	for _, req := range []sweep.Request{
		{Side: sweep.Buy, Lots: 21, ParticipationBPS: 10000},
		{Side: sweep.Buy, Lots: 21, ParticipationBPS: 5000, UseLimit: true, LimitTick: 10002},
		{Side: sweep.Buy, Lots: 21, ParticipationBPS: 10000, UseBudget: true, BudgetTickLots: 100015},
		{Side: sweep.Sell, Lots: 40, ParticipationBPS: 10000},
	} {
		r, e := sweep.Compute(ctx, b, req)
		if e != nil {
			return e
		}
		levels := asks
		if req.Side == sweep.Sell {
			levels = bids
		}
		remaining := req.Lots
		budget := req.BudgetTickLots
		total := new(big.Int)
		parts := 0
		for i, l := range levels {
			if remaining == 0 {
				break
			}
			if req.UseLimit && ((req.Side == sweep.Buy && l.PriceTick > req.LimitTick) || (req.Side == sweep.Sell && l.PriceTick < req.LimitTick)) {
				break
			}
			n := min(remaining, l.VolumeLots*uint64(req.ParticipationBPS)/10000)
			if req.UseBudget {
				n = min(n, budget/uint64(l.PriceTick))
			}
			if n == 0 {
				if req.UseBudget && budget < uint64(l.PriceTick) {
					break
				}
				continue
			}
			if parts >= len(r.Parts) || r.Parts[parts].Rank != i || r.Parts[parts].PriceTick != l.PriceTick || r.Parts[parts].TakenLots != n || r.Parts[parts].AvailableLots != l.VolumeLots*uint64(req.ParticipationBPS)/10000 {
				return fmt.Errorf("depth witness rank=%d", i)
			}
			v := new(big.Int).Mul(big.NewInt(l.PriceTick), new(big.Int).SetUint64(n))
			total.Add(total, v)
			if req.UseBudget {
				budget -= v.Uint64()
			}
			remaining -= n
			parts++
		}
		if r.Taken != req.Lots-remaining || r.Remaining != remaining || r.Notional.Cmp(total) != 0 || len(r.Parts) != parts {
			return fmt.Errorf("sweep independent sum")
		}
		if r.Taken > 0 && r.VWAP.Cmp(new(big.Rat).SetFrac(total, new(big.Int).SetUint64(r.Taken))) != 0 {
			return fmt.Errorf("sweep rational VWAP")
		}
		fmt.Printf("modeled side=%d participation=%d requested=%d taken=%d residual=%d stop=%d notional=%s\n", req.Side, req.ParticipationBPS, req.Lots, r.Taken, r.Remaining, r.Stop, r.Notional)
	}
	return nil
}

func marks(ctx context.Context, prices []execution) ([]int64, error) {
	var losses []int64
	for i, f := range prices {
		t := int64(i+1) * 100 * sec
		sign := int64(1)
		side := impact.Buy
		if f.side == cvd.Sell {
			sign = -1
			side = impact.Sell
		}
		ref := impact.Quote{EventNS: t, AvailableNS: t, BidTick: 9999, AskTick: 10001}
		order := impact.Order{Side: side, Lots: f.lots, DecisionNS: t, Reference: ref}
		// The reported fill is independent of the simulated book; the mark feed
		// contains a revision delivered too late to enter the horizon information set.
		baseFill := impact.Fill{Sequence: 1, EventNS: t + sec, AvailableNS: t + 2*sec, PriceTick: f.price, Lots: f.lots}
		cut := t + 25*sec
		for _, h := range []int64{1, 15, 60} {
			due := baseFill.EventNS + h*sec
			feed := []asof.Observation{{EventNS: due, AvailableNS: due, Revision: 1, Valid: i%4 != 0}, {EventNS: due, AvailableNS: due + sec, Revision: 2, Valid: true}}
			a, e := asof.JoinAt(ctx, feed, due, asof.Options{MaxAgeNS: 0, MaxObservations: 2, MaxQueries: 1})
			if e != nil {
				return nil, e
			}
			if a.Consumed != 1 || a.Matches[0].Index != 0 {
				return nil, fmt.Errorf("mark revision leakage")
			}
			fill := baseFill
			if due <= cut && a.Matches[0].Status == asof.Ready {
				fill.HasMark = true
				fill.Mark = impact.Quote{EventNS: due, AvailableNS: due, BidTick: 10001, AskTick: 10003}
			}
			r, e := impact.Measure(ctx, order, []impact.Fill{fill}, impact.Options{HorizonNS: h * sec, MaxAgeNS: 0, CutNS: cut})
			if e != nil {
				return nil, e
			}
			want := big.NewRat(sign*(f.price-10000), 1)
			if r.FilledLots != f.lots || r.CostAll.Cmp(want) != 0 || r.PendingLots+r.MissingLots+r.MatchedLots != f.lots {
				return nil, fmt.Errorf("confirmed cost identity")
			}
			if fill.HasMark {
				if r.MatchedLots != f.lots || new(big.Rat).Add(r.CostMatched, r.MarkoutMatched).Cmp(r.MoveMatched) != 0 || r.MoveMatched.Cmp(big.NewRat(2*sign, 1)) != 0 {
					return nil, fmt.Errorf("markout sign or cohort")
				}
			} else {
				wantPending, wantMissing := uint64(0), f.lots
				if due > cut {
					wantPending, wantMissing = f.lots, 0
				}
				if r.MatchedLots != 0 || r.PendingLots != wantPending || r.MissingLots != wantMissing || r.CostMatched != nil || r.MoveMatched != nil || r.MarkoutMatched != nil {
					return nil, fmt.Errorf("fabricated mark or wrong cut status")
				}
			}
			fmt.Printf("confirmed order=%d horizon=%ds filled=%d matched=%d missing=%d pending=%d cost/tick=%s\n", i, h, r.FilledLots, r.MatchedLots, r.MissingLots, r.PendingLots, r.CostAll.RatString())
		}
		// One completed fill per order, identical unit and cost definition. The
		// sample measures execution cost, not horizon P&L or a cash ledger.
		v := new(big.Int).Mul(big.NewInt(sign*(f.price-10000)), new(big.Int).SetUint64(f.lots))
		if !v.IsInt64() {
			return nil, fmt.Errorf("tick-lot loss overflow")
		}
		losses = append(losses, v.Int64())
	}
	return losses, nil
}

func run(ctx context.Context) error {
	if err := book(ctx); err != nil {
		return err
	}
	// Confirmed tape and orders have independent identities. Unclassified trades
	// contribute volume to VWAP/profile, but do not fabricate signed CVD evidence.
	trades := []execution{{10001, 7, cvd.Buy}, {10002, 10, cvd.Buy}, {9998, 5, cvd.Sell}, {10003, 3, cvd.Unknown}, {10000, 4, cvd.Buy}, {9999, 2, cvd.Sell}, {10002, 5, cvd.Buy}, {10004, 2, cvd.Buy}}
	vp := make([]volumeprofile.Trade, len(trades))
	cv := make([]cvd.Trade, len(trades))
	p, q := make([]float64, len(trades)), make([]float64, len(trades))
	reset := make([]bool, len(trades))
	reset[0] = true
	var lots, unknown uint64
	var delta, nominal int64
	for i, t := range trades {
		vp[i] = volumeprofile.Trade{PriceTick: t.price, VolumeLots: t.lots}
		cv[i] = cvd.Trade{Volume: t.lots, Side: t.side}
		p[i], q[i] = float64(t.price), float64(t.lots)
		lots += t.lots
		nominal += t.price * int64(t.lots)
		switch t.side {
		case cvd.Buy:
			delta += int64(t.lots)
		case cvd.Sell:
			delta -= int64(t.lots)
		default:
			unknown += t.lots
		}
	}
	v, e := vwap.ComputeDefault(ctx, p, q, reset)
	if e != nil {
		return e
	}
	c, e := cvd.ComputeTracked(ctx, cv, reset, cvd.ExchangeAggressor)
	if e != nil {
		return e
	}
	pr, e := volumeprofile.Compute70Percent(ctx, vp, 9990, 1, 30)
	if e != nil {
		return e
	}
	last := len(trades) - 1
	if !v.Valid[last] || math.Abs(v.Values[last]-float64(nominal)/float64(lots)) > 1e-10 || c.Cumulative[last] != delta || c.UnknownVolume[last] != unknown || c.Complete[last] || pr.TotalVolume != lots {
		return fmt.Errorf("executed tape reconciliation")
	}
	for i, n := range pr.BinVolumes {
		var want uint64
		for _, t := range trades {
			if t.price == 9990+int64(i) {
				want += t.lots
			}
		}
		if n != want {
			return fmt.Errorf("profile bin %d", i)
		}
	}
	fmt.Printf("tape lots=%d vwap=%.6f delta=%d unknown=%d poc=%d value_area=%d..%d\n", lots, v.Values[last], delta, unknown, 9990+pr.POC, 9990+pr.VAL, 9990+pr.VAH)
	// A separate fixed-size cohort makes costs comparable. It is not the tape ledger.
	orders := []execution{{10001, 5, cvd.Buy}, {10003, 5, cvd.Buy}, {9998, 5, cvd.Sell}, {9999, 5, cvd.Buy}, {10002, 5, cvd.Sell}, {10004, 5, cvd.Buy}, {9997, 5, cvd.Sell}}
	loss, e := marks(ctx, orders)
	if e != nil {
		return e
	}
	r, e := tailrisk.Compute(ctx, loss, tailrisk.Level{Numerator: 4, Denominator: 5})
	if e != nil {
		return e
	}
	// Independent small integer oracle: each loss has five equal subunits;
	// select the worst len(loss) subunits (20% tail), including partial ties.
	var expanded []int64
	for _, v := range loss {
		for j := 0; j < 5; j++ {
			expanded = append(expanded, v)
		}
	}
	slices.Sort(expanded)
	var sum int64
	for _, v := range expanded[len(expanded)-len(loss):] {
		sum += v
	}
	wantES := big.NewRat(sum, int64(len(loss)))
	wantVaR := expanded[4*len(loss)-1]
	if !r.Defined || r.N != len(loss) || r.VaR != wantVaR || r.ESNumerator != wantES.Num().String() || r.ESDenominator != wantES.Denom().String() {
		return fmt.Errorf("cost cohort or exact tail witness")
	}
	fmt.Printf("confirmed cost unit=tick-lot cohort=%d VaR=%d ES=%s/%s\n", r.N, r.VaR, r.ESNumerator, r.ESDenominator)
	return nil
}
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("PASS liquidity_execution_audit")

	// Output:
	// modeled side=1 participation=10000 requested=21 taken=21 residual=0 stop=1 notional=210044
	// modeled side=1 participation=5000 requested=21 taken=8 residual=13 stop=2 notional=80013
	// modeled side=1 participation=10000 requested=21 taken=10 residual=11 stop=3 notional=100013
	// modeled side=2 participation=10000 requested=40 taken=32 residual=8 stop=4 notional=319948
	// tape lots=38 vwap=10001.105263 delta=21 unknown=3 poc=10002 value_area=10000..10003
	// confirmed order=0 horizon=1s filled=5 matched=0 missing=5 pending=0 cost/tick=1
	// confirmed order=0 horizon=15s filled=5 matched=0 missing=5 pending=0 cost/tick=1
	// confirmed order=0 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=1
	// confirmed order=1 horizon=1s filled=5 matched=5 missing=0 pending=0 cost/tick=3
	// confirmed order=1 horizon=15s filled=5 matched=5 missing=0 pending=0 cost/tick=3
	// confirmed order=1 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=3
	// confirmed order=2 horizon=1s filled=5 matched=5 missing=0 pending=0 cost/tick=2
	// confirmed order=2 horizon=15s filled=5 matched=5 missing=0 pending=0 cost/tick=2
	// confirmed order=2 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=2
	// confirmed order=3 horizon=1s filled=5 matched=5 missing=0 pending=0 cost/tick=-1
	// confirmed order=3 horizon=15s filled=5 matched=5 missing=0 pending=0 cost/tick=-1
	// confirmed order=3 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=-1
	// confirmed order=4 horizon=1s filled=5 matched=0 missing=5 pending=0 cost/tick=-2
	// confirmed order=4 horizon=15s filled=5 matched=0 missing=5 pending=0 cost/tick=-2
	// confirmed order=4 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=-2
	// confirmed order=5 horizon=1s filled=5 matched=5 missing=0 pending=0 cost/tick=4
	// confirmed order=5 horizon=15s filled=5 matched=5 missing=0 pending=0 cost/tick=4
	// confirmed order=5 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=4
	// confirmed order=6 horizon=1s filled=5 matched=5 missing=0 pending=0 cost/tick=3
	// confirmed order=6 horizon=15s filled=5 matched=5 missing=0 pending=0 cost/tick=3
	// confirmed order=6 horizon=60s filled=5 matched=0 missing=0 pending=5 cost/tick=3
	// confirmed cost unit=tick-lot cohort=7 VaR=15 ES=130/7
	// PASS liquidity_execution_audit
}
