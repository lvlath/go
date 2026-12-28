// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep_test demonstrates reproducible execution-scenario analysis.
// All books below are engineered, market-shaped fixtures, not live quotations.
// AI-Hints: a modeled Part is never an exchange confirmation or liquidity reserve.
package sweep_test

import (
	"context"
	"fmt"
	"math/big"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/orderbook"
)

// ExampleCompute_budgetedPurchase models a 100 USDT XRP acquisition envelope.
// The grid is 0.0001 USDT per tick and 0.1 XRP per lot. A tick-lot is 0.00001
// USDT; 100 USDT therefore becomes 10,000,000 tick-lots before fees.
// The desired 150 XRP is a quantity target, while budget is a separate ceiling.
// Process: admit a complete L2 snapshot, sweep beyond K=1, then inspect the
// final partial rank and convert the exact nominal back into quote currency.
// This is an engineered fixture; it is not an order placement or a live quote.
func ExampleCompute_budgetedPurchase() {
	ctx := context.Background()
	bids := []orderbook.Level{
		{PriceTick: 7699, VolumeLots: 610},
		{PriceTick: 7698, VolumeLots: 320},
		{PriceTick: 7697, VolumeLots: 900},
		{PriceTick: 7695, VolumeLots: 1100},
		{PriceTick: 7694, VolumeLots: 560},
		{PriceTick: 7692, VolumeLots: 1420},
		{PriceTick: 7690, VolumeLots: 880},
		{PriceTick: 7688, VolumeLots: 250},
		{PriceTick: 7687, VolumeLots: 1950},
		{PriceTick: 7685, VolumeLots: 1040},
		{PriceTick: 7683, VolumeLots: 690},
		{PriceTick: 7680, VolumeLots: 2400},
	}
	asks := []orderbook.Level{
		{PriceTick: 7700, VolumeLots: 400},
		{PriceTick: 7701, VolumeLots: 520},
		{PriceTick: 7702, VolumeLots: 700},
		{PriceTick: 7703, VolumeLots: 900},
		{PriceTick: 7705, VolumeLots: 260},
		{PriceTick: 7706, VolumeLots: 1450},
		{PriceTick: 7708, VolumeLots: 610},
		{PriceTick: 7710, VolumeLots: 1900},
		{PriceTick: 7711, VolumeLots: 420},
		{PriceTick: 7713, VolumeLots: 2100},
		{PriceTick: 7715, VolumeLots: 1100},
		{PriceTick: 7718, VolumeLots: 3000},
	}
	// K selects feature depth only; every supplied rank remains readable.
	snapshot, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("snapshot:", err)
		return
	}
	req := sweep.Request{Side: sweep.Buy, Lots: 1500, ParticipationBPS: sweep.FullBPS,
		UseBudget: true, BudgetTickLots: 10_000_000}
	result, err := sweep.Compute(ctx, snapshot, req)
	if err != nil {
		fmt.Println("sweep:", err)
		return
	}
	// The exact budget bound proves Uint64 is safe for this particular result.
	unspent := req.BudgetTickLots - result.Notional.Uint64()
	spentUSDT := new(big.Rat).SetFrac(result.Notional, big.NewInt(100_000))
	last, err := result.Part(len(result.Parts) - 1)
	if err != nil {
		fmt.Println("part:", err)
		return
	}
	fmt.Printf("buy requested=%d taken=%d remaining=%d checked=%d stop=%d\n",
		result.Requested, result.Taken, result.Remaining, result.Checked, result.Stop)
	fmt.Printf("nominal=%s spent_USDT=%s unspent_tick_lots=%d\n", result.Notional, spentUSDT.FloatString(5), unspent)
	fmt.Printf("last rank=%d price=%d available=%d taken=%d\n", last.Rank, last.PriceTick, last.AvailableLots, last.TakenLots)
	fmt.Printf("VWAP_ticks=%s cost_from_best_ticks=%s\n", result.VWAP.RatString(), result.CostFromBest.RatString())
	// Output:
	// buy requested=1500 taken=1298 remaining=202 checked=3 stop=3
	// nominal=9995876 spent_USDT=99.95876 unspent_tick_lots=4124
	// last rank=2 price=7702 available=700 taken=378
	// VWAP_ticks=454358/59 cost_from_best_ticks=58/59
}

// ExampleCompute_inventoryExitFloor models an inventory reduction with a hard
// minimum acceptable bid. Prices are XRP/USDT-like ticks and lots are 0.1 XRP.
// The limit is inclusive: liquidity exactly at 7695 is admitted, but the next
// lower quote must not be used. The unmet position remains the application's
// responsibility. The modeled nominal is gross revenue, before fees.
func ExampleCompute_inventoryExitFloor() {
	ctx := context.Background()
	bids := []orderbook.Level{
		{PriceTick: 7699, VolumeLots: 250},
		{PriceTick: 7697, VolumeLots: 480},
		{PriceTick: 7695, VolumeLots: 120},
		{PriceTick: 7694, VolumeLots: 730},
		{PriceTick: 7693, VolumeLots: 1450},
		{PriceTick: 7691, VolumeLots: 680},
		{PriceTick: 7689, VolumeLots: 450},
		{PriceTick: 7688, VolumeLots: 890},
		{PriceTick: 7686, VolumeLots: 2300},
		{PriceTick: 7684, VolumeLots: 640},
		{PriceTick: 7681, VolumeLots: 1900},
		{PriceTick: 7678, VolumeLots: 750},
	}
	asks := []orderbook.Level{
		{PriceTick: 7701, VolumeLots: 180},
		{PriceTick: 7702, VolumeLots: 650},
		{PriceTick: 7704, VolumeLots: 410},
		{PriceTick: 7705, VolumeLots: 900},
		{PriceTick: 7707, VolumeLots: 1200},
		{PriceTick: 7709, VolumeLots: 280},
		{PriceTick: 7710, VolumeLots: 770},
		{PriceTick: 7712, VolumeLots: 1600},
		{PriceTick: 7715, VolumeLots: 690},
		{PriceTick: 7717, VolumeLots: 2100},
		{PriceTick: 7720, VolumeLots: 850},
		{PriceTick: 7725, VolumeLots: 3000},
	}
	// K selects feature depth only; every supplied rank remains readable.
	snapshot, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("snapshot:", err)
		return
	}
	req := sweep.Request{Side: sweep.Sell, Lots: 1000, ParticipationBPS: sweep.FullBPS,
		UseLimit: true, LimitTick: 7695}
	result, err := sweep.Compute(ctx, snapshot, req)
	if err != nil {
		fmt.Println("sweep:", err)
		return
	}
	last, err := result.Part(len(result.Parts) - 1)
	if err != nil {
		fmt.Println("part:", err)
		return
	}
	fmt.Printf("sell taken=%d open_lots=%d checked=%d price_stop=%t\n",
		result.Taken, result.Remaining, result.Checked, result.Stop == sweep.PriceLimit)
	fmt.Printf("last_admitted_tick=%d floor=%d gross_tick_lots=%s\n", last.PriceTick, req.LimitTick, result.Notional)
	fmt.Printf("VWAP_ticks=%s adverse_ticks=%s\n", result.VWAP.RatString(), result.CostFromBest.RatString())
	// Output:
	// sell taken=850 open_lots=150 checked=4 price_stop=true
	// last_admitted_tick=7695 floor=7695 gross_tick_lots=6542710
	// VWAP_ticks=654271/85 adverse_ticks=144/85
}

// ExampleCompute_participationRounding models a small-capacity probe at 1%
// of each displayed rank. Thin quotes at ranks zero and three cannot provide
// one whole lot; their fractional allowances are discarded independently.
// The diagnostic still uses the original best ask at 7700, not the first fill.
// This is useful when comparing coarse and fine quantity grids before replay.
func ExampleCompute_participationRounding() {
	ctx := context.Background()
	bids := []orderbook.Level{
		{PriceTick: 7699, VolumeLots: 140},
		{PriceTick: 7698, VolumeLots: 90},
		{PriceTick: 7696, VolumeLots: 320},
		{PriceTick: 7695, VolumeLots: 199},
		{PriceTick: 7693, VolumeLots: 420},
		{PriceTick: 7692, VolumeLots: 275},
		{PriceTick: 7690, VolumeLots: 860},
		{PriceTick: 7688, VolumeLots: 1100},
		{PriceTick: 7685, VolumeLots: 155},
		{PriceTick: 7683, VolumeLots: 680},
		{PriceTick: 7681, VolumeLots: 1900},
		{PriceTick: 7679, VolumeLots: 750},
	}
	asks := []orderbook.Level{
		{PriceTick: 7700, VolumeLots: 99},
		{PriceTick: 7701, VolumeLots: 199},
		{PriceTick: 7702, VolumeLots: 250},
		{PriceTick: 7704, VolumeLots: 20},
		{PriceTick: 7705, VolumeLots: 599},
		{PriceTick: 7707, VolumeLots: 900},
		{PriceTick: 7708, VolumeLots: 81},
		{PriceTick: 7710, VolumeLots: 2500},
		{PriceTick: 7711, VolumeLots: 120},
		{PriceTick: 7713, VolumeLots: 500},
		{PriceTick: 7716, VolumeLots: 1300},
		{PriceTick: 7720, VolumeLots: 4000},
	}
	// K selects feature depth only; every supplied rank remains readable.
	snapshot, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("snapshot:", err)
		return
	}
	req := sweep.Request{Side: sweep.Buy, Lots: 8, ParticipationBPS: 100}
	result, err := sweep.Compute(ctx, snapshot, req)
	if err != nil {
		fmt.Println("sweep:", err)
		return
	}
	fmt.Printf("participation_bps=%d checked=%d parts=%d filled=%t\n",
		req.ParticipationBPS, result.Checked, len(result.Parts), result.Stop == sweep.Filled)
	// Rank is deliberately not reconstructed from the position in Parts.
	for _, part := range result.Parts {
		fmt.Printf("rank=%d tick=%d available=%d taken=%d\n", part.Rank, part.PriceTick, part.AvailableLots, part.TakenLots)
	}
	fmt.Printf("best_tick=%d nominal=%s VWAP_ticks=%s adverse_ticks=%s\n",
		asks[0].PriceTick, result.Notional, result.VWAP.RatString(), result.CostFromBest.RatString())
	// Output:
	// participation_bps=100 checked=5 parts=3 filled=true
	// rank=1 tick=7701 available=1 taken=1
	// rank=2 tick=7702 available=2 taken=2
	// rank=4 tick=7705 available=5 taken=5
	// best_tick=7700 nominal=61630 VWAP_ticks=30815/4 adverse_ticks=15/4
}

// ExampleCompute_thinDepth models a BTC/USDT-like acquisition during a thin
// displayed-liquidity episode, on a 0.1 USDT tick and 0.0001 BTC lot grid.
// The operator asks for 0.01 BTC but permits only half of each visible rank.
// All 12 ask ranks are exhausted before the target is met. Report the unmet
// inventory requirement explicitly; do not price it at the last visible quote.
func ExampleCompute_thinDepth() {
	ctx := context.Background()
	bids := []orderbook.Level{
		{PriceTick: 1003999, VolumeLots: 11},
		{PriceTick: 1003997, VolumeLots: 7},
		{PriceTick: 1003992, VolumeLots: 14},
		{PriceTick: 1003988, VolumeLots: 12},
		{PriceTick: 1003980, VolumeLots: 4},
		{PriceTick: 1003977, VolumeLots: 18},
		{PriceTick: 1003970, VolumeLots: 7},
		{PriceTick: 1003965, VolumeLots: 24},
		{PriceTick: 1003950, VolumeLots: 16},
		{PriceTick: 1003941, VolumeLots: 11},
		{PriceTick: 1003930, VolumeLots: 12},
		{PriceTick: 1003910, VolumeLots: 21},
	}
	asks := []orderbook.Level{
		{PriceTick: 1004000, VolumeLots: 13},
		{PriceTick: 1004002, VolumeLots: 8},
		{PriceTick: 1004005, VolumeLots: 21},
		{PriceTick: 1004009, VolumeLots: 5},
		{PriceTick: 1004014, VolumeLots: 34},
		{PriceTick: 1004020, VolumeLots: 12},
		{PriceTick: 1004030, VolumeLots: 8},
		{PriceTick: 1004036, VolumeLots: 16},
		{PriceTick: 1004041, VolumeLots: 7},
		{PriceTick: 1004050, VolumeLots: 18},
		{PriceTick: 1004065, VolumeLots: 5},
		{PriceTick: 1004080, VolumeLots: 10},
	}
	// K selects feature depth only; every supplied rank remains readable.
	snapshot, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("snapshot:", err)
		return
	}
	req := sweep.Request{Side: sweep.Buy, Lots: 100, ParticipationBPS: 5000}
	result, err := sweep.Compute(ctx, snapshot, req)
	if err != nil {
		fmt.Println("sweep:", err)
		return
	}
	fmt.Printf("thin_depth requested=%d modeled=%d unmet=%d checked=%d parts=%d end_of_book=%t\n",
		result.Requested, result.Taken, result.Remaining, result.Checked, len(result.Parts), result.Stop == sweep.EndOfBook)
	fmt.Printf("gross_tick_lots=%s VWAP_ticks=%s cost_from_best_ticks=%s\n",
		result.Notional, result.VWAP.RatString(), result.CostFromBest.RatString())
	// This converts only taken lots. The remaining exposure has no execution price.
	modeledBTC := new(big.Rat).SetFrac(new(big.Int).SetUint64(result.Taken), big.NewInt(10000))
	fmt.Printf("modeled_BTC=%s\n", modeledBTC.FloatString(4))
	// Output:
	// thin_depth requested=100 modeled=76 unmet=24 checked=12 parts=12 end_of_book=true
	// gross_tick_lots=76305945 VWAP_ticks=76305945/76 cost_from_best_ticks=1945/76
	// modeled_BTC=0.0076
}

// ExampleCompute_independentScenarios compares three alternative ETH/USDT-like
// acquisition policies on one immutable observation. The grid is 0.01 USDT
// per tick and 0.001 ETH per lot. All three requests target 1.8 ETH.
// The first consumes full displayed depth; the second caps each rank and uses
// a price limit; the third imposes a nominal ceiling. They are alternatives,
// not sequential orders: external accounting is required before reusing depth.
// Mutating one caller-owned witness cannot change the observation or a replay.
func ExampleCompute_independentScenarios() {
	ctx := context.Background()
	bids := []orderbook.Level{
		{PriceTick: 350000, VolumeLots: 900},
		{PriceTick: 349995, VolumeLots: 1400},
		{PriceTick: 349990, VolumeLots: 770},
		{PriceTick: 349980, VolumeLots: 1100},
		{PriceTick: 349965, VolumeLots: 2300},
		{PriceTick: 349950, VolumeLots: 670},
		{PriceTick: 349940, VolumeLots: 540},
		{PriceTick: 349920, VolumeLots: 1900},
		{PriceTick: 349900, VolumeLots: 3400},
		{PriceTick: 349875, VolumeLots: 1750},
		{PriceTick: 349850, VolumeLots: 2300},
		{PriceTick: 349800, VolumeLots: 4000},
	}
	asks := []orderbook.Level{
		{PriceTick: 350010, VolumeLots: 1000},
		{PriceTick: 350020, VolumeLots: 2000},
		{PriceTick: 350035, VolumeLots: 1500},
		{PriceTick: 350050, VolumeLots: 420},
		{PriceTick: 350065, VolumeLots: 1800},
		{PriceTick: 350080, VolumeLots: 750},
		{PriceTick: 350100, VolumeLots: 1300},
		{PriceTick: 350125, VolumeLots: 2300},
		{PriceTick: 350150, VolumeLots: 900},
		{PriceTick: 350180, VolumeLots: 2700},
		{PriceTick: 350200, VolumeLots: 1800},
		{PriceTick: 350250, VolumeLots: 4000},
	}
	// K selects feature depth only; every supplied rank remains readable.
	snapshot, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("snapshot:", err)
		return
	}
	scenarios := []struct {
		name    string
		request sweep.Request
	}{
		{"full", sweep.Request{Side: sweep.Buy, Lots: 1800, ParticipationBPS: sweep.FullBPS}},
		{"capped", sweep.Request{Side: sweep.Buy, Lots: 1800, ParticipationBPS: 2500, UseLimit: true, LimitTick: 350020}},
		{"budgeted", sweep.Request{Side: sweep.Buy, Lots: 1800, ParticipationBPS: sweep.FullBPS, UseBudget: true, BudgetTickLots: 400_000_000}},
	}
	var firstNominal string
	for i, scenario := range scenarios {
		result, err := sweep.Compute(ctx, snapshot, scenario.request)
		if err != nil {
			fmt.Println("sweep:", err)
			return
		}
		fmt.Printf("%s taken=%d remaining=%d checked=%d stop=%d nominal=%s\n",
			scenario.name, result.Taken, result.Remaining, result.Checked, result.Stop, result.Notional)
		if i == 0 {
			firstNominal = result.Notional.String()
			// Deliberately invalidate only the local diagnostic copy, never the book.
			result.Notional.SetInt64(0)
			result.Parts[0] = sweep.Part{}
		}
	}
	replay, err := sweep.Compute(ctx, snapshot, scenarios[0].request)
	if err != nil {
		fmt.Println("replay:", err)
		return
	}
	best, err := snapshot.Ask(0)
	if err != nil {
		fmt.Println("best ask:", err)
		return
	}
	fmt.Printf("replay_nominal_unchanged=%t snapshot_best_lots=%d\n", replay.Notional.String() == firstNominal, best.VolumeLots)
	// Output:
	// full taken=1800 remaining=0 checked=2 stop=1 nominal=630026000
	// capped taken=750 remaining=1050 checked=3 stop=2 nominal=262512500
	// budgeted taken=1142 remaining=658 checked=2 stop=3 nominal=399712840
	// replay_nominal_unchanged=true snapshot_best_lots=1000
}
