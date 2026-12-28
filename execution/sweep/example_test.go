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

// ExampleCompute_budgetedPurchase audits a quote-currency acquisition envelope
// before a treasury or inventory-rebalancing request is admitted for review.
//
// Scenario:
//   - An XRP/USDT-like market exposes uneven aggregated quantities at 12 ranks
//     on both sides. A 150 XRP target competes with a strict 100 USDT cash cap.
//   - A research policy requires at least 125 XRP of modeled accessible size.
//     First measure the gross ceiling; then reserve 0.10 USDT for external fees
//     and limit the price to 0.7702 USDT/XRP. No exchange order is sent.
//
// Grid and data:
//   - 0.0001 USDT/XRP per tick, 0.1 XRP per lot, 0.00001 USDT per tick-lot.
//   - Engineered L2 observation, not a current quote or a confirmed trade.
//
// Process:
//   - Admit the full book with feature K=1; do not discard the deeper ranks.
//   - Apply the explicit budget facade, inspect the binding partial rank and
//     reconcile exact tick-lots with the caller's quote-currency ceiling.
//   - Re-evaluate with the reserved-fee envelope and inclusive price ceiling.
//     Decide only whether the scenario meets the modeled minimum size.
//
// Complexity:
//   - Each independent Compute call takes O(d) time and O(k) result space.
//
// AI-Hints:
//   - The reserved fee is a caller allowance, not a fee computed by sweep.
//   - Do not resubmit the unspent cash as a new signal or treat the two scenarios as fills.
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
	result, err := sweep.ComputeBuyBudget(ctx, snapshot, req.Lots, req.ParticipationBPS, req.BudgetTickLots)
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
	// Reserve an explicit 0.10 USDT in the caller's cash envelope before the
	// alternative sweep. This is not a commission calculation or a second fill.
	const feeReserveTickLots uint64 = 10_000
	const minimumLots uint64 = 1250
	const ceilingTick int64 = 7702
	candidate, err := sweep.ComputeBuyBudgetLimit(ctx, snapshot, req.Lots, req.ParticipationBPS, ceilingTick, req.BudgetTickLots-feeReserveTickLots)
	if err != nil {
		fmt.Println("reserved scenario:", err)
		return
	}
	// The result's bounded nominal and the reserve together must fit total cash.
	cashUsed := candidate.Notional.Uint64() + feeReserveTickLots
	admitted := candidate.Taken >= minimumLots && cashUsed <= req.BudgetTickLots
	fmt.Printf("reserved_model_lots=%d gross_tick_lots=%s reserved_cash_tick_lots=%d minimum_size_met=%t\n", candidate.Taken, candidate.Notional, cashUsed, admitted)
	// Output:
	// buy requested=1500 taken=1298 remaining=202 checked=3 stop=3
	// nominal=9995876 spent_USDT=99.95876 unspent_tick_lots=4124
	// last rank=2 price=7702 available=700 taken=378
	// VWAP_ticks=454358/59 cost_from_best_ticks=58/59
	// reserved_model_lots=1297 gross_tick_lots=9988174 reserved_cash_tick_lots=9998174 minimum_size_met=true
}

// ExampleCompute_inventoryExitFloor evaluates the feasible visible portion of
// a 100 XRP inventory reduction under a minimum acceptable sale price.
//
// Scenario:
//   - An inventory controller needs to assess how much can be reduced without
//     selling below 0.7695 USDT/XRP. A sparse band around the floor may leave
//     inventory unclosed even when many worse-priced bids remain visible.
//   - The risk report must retain the remaining position rather than treating a
//     successful calculation as a completed disposal.
//
// Grid and data:
//   - Engineered 12-by-12 XRP/USDT-like book, 0.0001 USDT/XRP tick, 0.1 XRP lot.
//
// Process:
//   - Apply the explicit sell floor, including equality; read the last accepted Part.
//   - Convert gross proceeds, residual inventory and modeled adverse quote amount
//     independently into the caller's units, then flag the remaining inventory.
//
// AI-Hints:
//   - The remaining position has no modeled execution price. The caller must
//     reconcile actual fills and fees before changing its holdings.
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
	result, err := sweep.ComputeSellLimit(ctx, snapshot, req.Lots, req.ParticipationBPS, req.LimitTick)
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
	// Convert modeled gross proceeds and the unmodeled inventory separately.
	const lotsPerXRP = 10
	const tickLotsPerUSDT = 100_000
	gross := new(big.Rat).SetFrac(result.Notional, big.NewInt(tickLotsPerUSDT))
	open := new(big.Rat).SetFrac(new(big.Int).SetUint64(result.Remaining), big.NewInt(lotsPerXRP))
	// Deterioration per lot times the selected quantity gives a quote-side
	// shortfall relative to original best bid, without another spread charge.
	adverse := new(big.Rat).Mul(result.CostFromBest, new(big.Rat).SetInt(new(big.Int).SetUint64(result.Taken)))
	adverse.Quo(adverse, big.NewRat(tickLotsPerUSDT, 1))
	fmt.Printf("gross_USDT=%s adverse_USDT=%s open_XRP=%s residual_review=%t\n", gross.FloatString(5), adverse.FloatString(5), open.FloatString(1), result.Remaining > 0)
	// Output:
	// sell taken=850 open_lots=150 checked=4 price_stop=true
	// last_admitted_tick=7695 floor=7695 gross_tick_lots=6542710
	// VWAP_ticks=654271/85 adverse_ticks=144/85
	// gross_USDT=65.42710 adverse_USDT=0.01440 open_XRP=15.0 residual_review=true
}

// ExampleCompute_participationRounding audits a legacy capacity policy against
// a finer instrument quantity grid without changing any displayed price.
//
// Scenario:
//   - An execution-research replay allows one percent of each displayed level
//     and targets 8 XRP. Legacy quantities were rounded to whole XRP, whereas
//     a new adapter stores tenth-XRP lots. This changes accessible liquidity.
//   - Thin quotes at ranks zero and three cannot fund one whole XRP lot, but
//     are not necessarily empty on the finer grid. Both policies must retain
//     the original best quote and discard each rank's fractional allowance.
//
// Grid and data:
//   - Engineered 12-by-12 book with a 0.0001 USDT/XRP tick; first use 1 XRP/lot.
//   - Refine the same physical quantities to 0.1 XRP/lot by an exact factor of ten.
//
// Process:
//   - Record the original ranks of the coarse positive parts and their exact cost.
//   - Admit the refined book and compare the same physical target, without
//     combining or consuming the two modeled witnesses.
//
// AI-Hints:
//   - Grid refinement changes the economic hypothesis, not merely formatting.
//   - Never carry fractional capacity to the next rank to simulate refinement.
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
	result, err := sweep.ComputeBuy(ctx, snapshot, req.Lots, req.ParticipationBPS)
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
	// The admitted snapshot owns its inputs; refining these fixture buffers
	// cannot change the coarse observation. Each fixture volume is below 4001,
	// so multiplying by ten is exact in uint64. A real adapter must prove that
	// bound for its own source values before conversion.
	const refinement uint64 = 10
	for i := range bids {
		bids[i].VolumeLots *= refinement
	}
	for i := range asks {
		asks[i].VolumeLots *= refinement
	}
	fineBook, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		fmt.Println("refined snapshot:", err)
		return
	}
	fine, err := sweep.ComputeBuy(ctx, fineBook, req.Lots*refinement, req.ParticipationBPS)
	if err != nil {
		fmt.Println("refined sweep:", err)
		return
	}
	first, err := fine.Part(0)
	if err != nil {
		fmt.Println("refined part:", err)
		return
	}
	// Convert the modeled fine-grid lots to the coarse physical unit exactly.
	fineXRP := new(big.Rat).SetFrac(new(big.Int).SetUint64(fine.Taken), new(big.Int).SetUint64(refinement))
	fmt.Printf("refined_XRP=%s first_rank=%d first_available_lots=%d adverse_ticks=%s\n", fineXRP.FloatString(1), first.Rank, first.AvailableLots, fine.CostFromBest.RatString())
	// Output:
	// participation_bps=100 checked=5 parts=3 filled=true
	// rank=1 tick=7701 available=1 taken=1
	// rank=2 tick=7702 available=2 taken=2
	// rank=4 tick=7705 available=5 taken=5
	// best_tick=7700 nominal=61630 VWAP_ticks=30815/4 adverse_ticks=15/4
	// refined_XRP=8.0 first_rank=0 first_available_lots=9 adverse_ticks=101/40
}

// ExampleCompute_thinDepth evaluates whether a liquidity-sensitive acquisition
// can meet a minimum size during an engineered BTC/USDT depth-stress episode.
//
// Scenario:
//   - A research replay targets 0.01 BTC but limits modeled participation to
//     half of each displayed level. A caller gate requires at least 0.009 BTC.
//   - The full visible book cannot supply that quantity under the stated policy;
//     treating the last price as executable for the residual would hide risk.
//
// Grid and data:
//   - Engineered 12-by-12 book, 0.1 USDT/BTC per tick, 0.0001 BTC per lot.
//
// Process:
//   - Sweep every ask rank independently of K, with the explicit capacity cap.
//   - Report exact modeled cost, fulfilled and unmet BTC, and the admission flag.
//     Preserve the uncovered requirement rather than inferring unseen depth.
//
// AI-Hints:
//   - A successful EndOfBook result is evidence of modeled shortfall, not an error
//     or an exchange rejection. Keep stale/missing source data separate.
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
	result, err := sweep.ComputeBuy(ctx, snapshot, req.Lots, req.ParticipationBPS)
	if err != nil {
		fmt.Println("sweep:", err)
		return
	}
	fmt.Printf("thin_depth requested=%d modeled=%d unmet=%d checked=%d parts=%d end_of_book=%t\n",
		result.Requested, result.Taken, result.Remaining, result.Checked, len(result.Parts), result.Stop == sweep.EndOfBook)
	fmt.Printf("gross_tick_lots=%s VWAP_ticks=%s cost_from_best_ticks=%s\n",
		result.Notional, result.VWAP.RatString(), result.CostFromBest.RatString())
	// Convert quantity and quote-currency amounts on their respective grids.
	const lotsPerBTC = 10_000
	const tickLotsPerUSDT = 100_000
	const minimumLots = 90
	modeledBTC := new(big.Rat).SetFrac(new(big.Int).SetUint64(result.Taken), big.NewInt(lotsPerBTC))
	unmetBTC := new(big.Rat).SetFrac(new(big.Int).SetUint64(result.Remaining), big.NewInt(lotsPerBTC))
	gross := new(big.Rat).SetFrac(result.Notional, big.NewInt(tickLotsPerUSDT))
	fmt.Printf("modeled_BTC=%s unmet_BTC=%s gross_USDT=%s minimum_size_met=%t\n", modeledBTC.FloatString(4), unmetBTC.FloatString(4), gross.FloatString(5), result.Taken >= minimumLots)
	// Output:
	// thin_depth requested=100 modeled=76 unmet=24 checked=12 parts=12 end_of_book=true
	// gross_tick_lots=76305945 VWAP_ticks=76305945/76 cost_from_best_ticks=1945/76
	// modeled_BTC=0.0076 unmet_BTC=0.0024 gross_USDT=763.05945 minimum_size_met=false
}

// ExampleCompute_independentScenarios compares alternative inventory acquisition
// policies on the same immutable ETH/USDT-like observation before shadow review.
//
// Scenario:
//   - Three proposed policies target 1.8 ETH: full displayed participation,
//     quarter participation with a price ceiling, and a smaller cash envelope.
//   - A separate review criterion requires the full target, no more than five
//     adverse ticks, and a gross quote ceiling of 6300.30 USDT. Do not rank
//     a smaller incomplete request as superior merely because it spends less.
//
// Grid and data:
//   - Engineered 12-by-12 book, 0.01 USDT/ETH per tick and 0.001 ETH per lot.
//
// Process:
//   - Compute three independent witnesses; evaluate exact amount and rational
//     deterioration against one common review criterion.
//   - Keep the candidate name, then deliberately mutate a local diagnostic
//     witness and verify the same snapshot reproduces its original result.
//
// AI-Hints:
//   - These are alternative hypotheses, never three cumulative executions.
//   - A modeled qualifying candidate does not authorize an order or prove a fill.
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
	// Review gates are application policy, not hidden defaults inside Compute.
	const reviewCashTickLots = 630_030_000
	maxAdverseTicks := big.NewRat(5, 1)
	maxGross := big.NewInt(reviewCashTickLots)
	selected := "none"
	var firstNominal string
	for i, scenario := range scenarios {
		result, err := sweep.Compute(ctx, snapshot, scenario.request)
		if err != nil {
			fmt.Println("sweep:", err)
			return
		}
		// Compare exact rationals and wide nominal without floating conversion.
		eligible := result.Stop == sweep.Filled && result.CostFromBest != nil &&
			result.CostFromBest.Cmp(maxAdverseTicks) <= 0 && result.Notional.Cmp(maxGross) <= 0
		if eligible && selected == "none" {
			// Select the first eligible policy in the caller's explicitly fixed order.
			selected = scenario.name
		}
		fmt.Printf("%s taken=%d remaining=%d checked=%d stop=%d nominal=%s eligible=%t\n",
			scenario.name, result.Taken, result.Remaining, result.Checked, result.Stop, result.Notional, eligible)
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
	fmt.Printf("selected_for_review=%s replay_nominal_unchanged=%t snapshot_best_lots=%d\n", selected, replay.Notional.String() == firstNominal, best.VolumeLots)
	// Output:
	// full taken=1800 remaining=0 checked=2 stop=1 nominal=630026000 eligible=true
	// capped taken=750 remaining=1050 checked=3 stop=2 nominal=262512500 eligible=false
	// budgeted taken=1142 remaining=658 checked=2 stop=3 nominal=399712840 eligible=false
	// selected_for_review=full replay_nominal_unchanged=true snapshot_best_lots=1000
}
