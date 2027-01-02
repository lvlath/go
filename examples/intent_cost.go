//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Focused synthetic intent audit: orderbook, sweep, impact and shortfall.
// All prices, lots, timestamps, and fee evidence are engineered, not venue records.
package main

import (
	"context"
	"fmt"
	"math/big"
	"os"

	"github.com/lvlath/go/execution/shortfall"
	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/impact"
	"github.com/lvlath/go/market/orderbook"
)

func run(ctx context.Context) error {
	const quantity uint64 = 20
	const scale uint64 = 2
	const decision int64 = 100
	const end int64 = 200
	const cut int64 = 230
	bids := []orderbook.Level{{PriceTick: 99, VolumeLots: 5}, {PriceTick: 98, VolumeLots: 4}, {PriceTick: 97, VolumeLots: 3}, {PriceTick: 96, VolumeLots: 2}, {PriceTick: 95, VolumeLots: 1}}
	asks := []orderbook.Level{{PriceTick: 101, VolumeLots: 2}, {PriceTick: 102, VolumeLots: 3}, {PriceTick: 103, VolumeLots: 1}, {PriceTick: 104, VolumeLots: 4}, {PriceTick: 105, VolumeLots: 2}}
	book, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		return err
	}
	m, err := book.Metrics()
	if err != nil {
		return err
	}
	if m.Mid.Cmp(big.NewRat(100, 1)) != 0 || m.AskCount != 5 {
		return fmt.Errorf("reference or book extent mismatch")
	}
	plan, err := sweep.ComputeBuy(ctx, book, quantity, sweep.FullBPS)
	if err != nil {
		return err
	}
	if plan.Taken != 12 || plan.Remaining != 8 || len(plan.Parts) != 5 || plan.VWAP == nil || plan.VWAP.Cmp(big.NewRat(1237, 12)) != 0 {
		return fmt.Errorf("unexpected sweep witness")
	}
	// The synthetic ledger is admitted only inside this experiment. Production
	// adapters must acquire confirmed executions independently from venue sources.
	order := impact.Order{Side: impact.Buy, Lots: quantity, DecisionNS: decision, Reference: impact.Quote{EventNS: decision, AvailableNS: decision, BidTick: m.BestBid.PriceTick, AskTick: m.BestAsk.PriceTick}}
	opts := shortfall.Options{EndNS: end, CutNS: cut, MaxAgeNS: 10, AtomsPerTickLot: scale, Complete: true, HasEndQuote: true, EndQuote: impact.Quote{EventNS: end, AvailableNS: end, BidTick: 105, AskTick: 107}}
	fees := [...]int64{3, -1, 0, 2, -2}
	fills := make([]shortfall.Fill, len(plan.Parts))
	cohort := make([]impact.Fill, len(plan.Parts))
	for i, p := range plan.Parts {
		if p.Rank != i || p.PriceTick != asks[i].PriceTick || p.TakenLots != asks[i].VolumeLots {
			return fmt.Errorf("rank %d differs from manual ledger", i)
		}
		event := decision + int64(i) + 1
		available := event + 1
		if i == len(plan.Parts)-1 {
			available = cut
		}
		seq := uint64(i) + 1
		fills[i] = shortfall.Fill{Sequence: seq, EventNS: event, AvailableNS: available, PriceTick: p.PriceTick, Lots: p.TakenLots, FeeKnown: true, FeeAtoms: fees[i]}
		cohort[i] = impact.Fill{Sequence: seq, EventNS: event, AvailableNS: available, PriceTick: p.PriceTick, Lots: p.TakenLots}
	}
	// This is a genuine separate per-fill impact horizon. Only CostAll participates
	// in the identity; absent per-fill marks do not fabricate movement observations.
	filled, err := impact.Measure(ctx, order, cohort, impact.Options{HorizonNS: 20, MaxAgeNS: 10, CutNS: cut})
	if err != nil {
		return err
	}
	r, err := shortfall.Measure(ctx, order, fills, opts)
	if err != nil {
		return err
	}
	denom := new(big.Int).Mul(new(big.Int).SetUint64(scale), new(big.Int).SetUint64(r.KnownLots))
	if denom.Sign() <= 0 || filled.CostAll == nil {
		return fmt.Errorf("undefined filled population")
	}
	normalized := new(big.Rat).Quo(r.PriceAtoms, new(big.Rat).SetInt(denom))
	if normalized.Cmp(filled.CostAll) != 0 || filled.CostAll.Cmp(big.NewRat(37, 12)) != 0 {
		return fmt.Errorf("filled price attribution mismatch")
	}
	// Independently hand-valued portfolio: ideal 240, actual 68; difference 172.
	if r.KnownLots != 12 || !r.ResidualKnown || r.ResidualLots != 8 || r.Pending || r.Incomplete || r.MissingMark || r.MissingFeeLots != 0 || r.FeeAtoms == nil || r.OpportunityAtoms == nil || r.TotalAtoms == nil || r.PriceAtoms.Cmp(big.NewRat(74, 1)) != 0 || r.FeeAtoms.Cmp(big.NewRat(2, 1)) != 0 || r.OpportunityAtoms.Cmp(big.NewRat(96, 1)) != 0 || r.TotalAtoms.Cmp(big.NewRat(172, 1)) != 0 {
		return fmt.Errorf("manual portfolio mismatch")
	}
	fmt.Printf("synthetic intention: Q=%d D=%s H=106 scale=%d\n", quantity, m.Mid.RatString(), scale)
	for _, f := range fills {
		fmt.Printf("fill %d: event=%d available=%d tick=%d lots=%d fee=%d\n", f.Sequence, f.EventNS, f.AvailableNS, f.PriceTick, f.Lots, f.FeeAtoms)
	}
	fmt.Printf("modeled: taken=%d residual=%d vwap=%s\n", plan.Taken, plan.Remaining, plan.VWAP.RatString())
	fmt.Printf("filled cost: %s ticks/lot\n", filled.CostAll.RatString())
	fmt.Printf("complete: price=%s fees=%s opportunity=%s total=%s atoms\n", r.PriceAtoms.RatString(), r.FeeAtoms.RatString(), r.OpportunityAtoms.RatString(), r.TotalAtoms.RatString())
	// Replay before horizon, then after horizon with an independently missing fee.
	early := opts
	early.CutNS = end - 1
	early.Complete = false
	early.HasEndQuote = false
	early.EndQuote = impact.Quote{}
	prefix, err := shortfall.Measure(ctx, order, fills[:4], early)
	if err != nil {
		return err
	}
	if prefix.KnownLots != 10 || prefix.ResidualKnown || prefix.ResidualLots != 0 || !prefix.Pending || !prefix.Incomplete || prefix.MissingMark || prefix.OpportunityAtoms != nil || prefix.TotalAtoms != nil || prefix.PriceAtoms.Cmp(big.NewRat(54, 1)) != 0 {
		return fmt.Errorf("invalid prefix masks")
	}
	fmt.Printf("pending: known=%d price=%s residual=unknown total=unknown\n", prefix.KnownLots, prefix.PriceAtoms.RatString())
	fills[4].FeeKnown = false
	fills[4].FeeAtoms = 0
	partial, err := shortfall.Measure(ctx, order, fills, opts)
	if err != nil {
		return err
	}
	if partial.MissingFeeLots != 2 || partial.FeeAtoms != nil || partial.TotalAtoms != nil || partial.OpportunityAtoms == nil || partial.OpportunityAtoms.Cmp(big.NewRat(96, 1)) != 0 || r.TotalAtoms.Cmp(big.NewRat(172, 1)) != 0 {
		return fmt.Errorf("fee evidence or ownership mismatch")
	}
	fmt.Printf("missing fee: lots=%d opportunity=%s total=unknown\n", partial.MissingFeeLots, partial.OpportunityAtoms.RatString())
	fmt.Println("PASS intent_cost")
	return nil
}

func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// synthetic intention: Q=20 D=100 H=106 scale=2
// fill 1: event=101 available=102 tick=101 lots=2 fee=3
// fill 2: event=102 available=103 tick=102 lots=3 fee=-1
// fill 3: event=103 available=104 tick=103 lots=1 fee=0
// fill 4: event=104 available=105 tick=104 lots=4 fee=2
// fill 5: event=105 available=230 tick=105 lots=2 fee=-2
// modeled: taken=12 residual=8 vwap=1237/12
// filled cost: 37/12 ticks/lot
// complete: price=74 fees=2 opportunity=96 total=172 atoms
// pending: known=10 price=54 residual=unknown total=unknown
// missing fee: lots=2 opportunity=96 total=unknown
// PASS intent_cost
