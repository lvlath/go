// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor_test demonstrates end-to-end realized PnL audit workflows.
// All journals are deterministic, engineered examples, not observed market data.
// AI-Hints: group closed cycles and settle costs before Compute; preserve Valid and exact strings.
package profitfactor_test

import (
	"context"
	"fmt"
	"math"
	"math/big"

	"github.com/lvlath/go/evaluation/profitfactor"
)

// ExampleCompute reconciles a futures desk's realized execution report against its net ledger.
// Small execution profits may become losses after fees and funding, while an open mark
// must not enter a completed-cycle performance report.
//
// Scenario:
//   - The accounting service has grouped fills by completed cycle and assigned costs in USD cents.
//   - The desk wants to compare pre-cost and net performance without including floating PnL.
//
// Implementation:
//   - Stage 1: admit only completed records and derive net PnL in the caller's accounting layer.
//   - Stage 2: compute separate reports for the same gross and net cycle populations.
//   - Stage 3: reconcile monetary totals and identify the change in win/loss classification.
//
// Behavior highlights:
//   - Funding debits are positive and credits negative; fixture amounts are bounded so subtraction is safe.
//   - Both reports have a positive loss denominator; the production ledger must check its own arithmetic.
//
// Complexity:
//   - Two linear Compute calls; caller-side gross/net preparation uses O(n) storage.
//
// AI-Hints:
//   - GrossProfitUnits in the net report means sum of positive net outcomes, not revenue before fees.
func ExampleCompute() {
	// The last record is still open; its mark is not realized PnL.
	journal := []struct {
		gross, fee, fundingDebit int64
		closed                   bool
	}{
		{12500, 350, 150, true}, {8200, 200, 0, true},
		{-4200, 250, 50, true}, {400, 500, 0, true},
		{5100, 100, 0, true}, {200, 200, 0, true},
		{-6900, 100, 0, true}, {3000, 200, -200, true},
		{9500, 400, 100, true}, {-1500, 100, 0, true},
		{1200, 200, 0, true}, {0, 0, 0, true},
		{45000, 500, 0, false},
	}
	gross := make([]int64, 0, len(journal))
	net := make([]int64, 0, len(journal))
	for _, cycle := range journal {
		if !cycle.closed {
			continue // Do not mix an open mark with completed-cycle results.
		}
		gross = append(gross, cycle.gross)
		net = append(net, cycle.gross-cycle.fee-cycle.fundingDebit)
	}
	ctx := context.Background()
	before, err := profitfactor.Compute(ctx, gross)
	if err != nil {
		fmt.Println("gross report:", err)
		return
	}
	after, err := profitfactor.Compute(ctx, net)
	if err != nil {
		fmt.Println("net report:", err)
		return
	}
	if !before.Valid || !after.Valid {
		fmt.Println("undefined report:", before.Reason, after.Reason)
		return
	}
	fmt.Printf("closed=%d excluded_open=%d\n", len(net), len(journal)-len(net))
	fmt.Printf("before_cost PF=%.4f wins=%d losses=%d flat=%d\n", before.Value, before.Wins, before.Losses, before.Flat)
	fmt.Printf("after_cost  PF=%.4f wins=%d losses=%d flat=%d\n", after.Value, after.Wins, after.Losses, after.Flat)
	fmt.Printf("net profit_cents=%s loss_cents=%s\n", after.GrossProfitUnits, after.GrossLossUnits)
	// Output:
	// closed=12 excluded_open=1
	// before_cost PF=3.1825 wins=8 losses=3 flat=1
	// after_cost  PF=2.8788 wins=6 losses=4 flat=2
	// net profit_cents=38000 loss_cents=13200
}

// ExampleCompute_centAudit compares two synthetic futures execution releases over 10,000 cycles.
// The newer release wins more often but its larger adverse fills consume more realized PnL.
//
// Scenario:
//   - Two disjoint, equally sized cohorts are admitted in the same currency and monetary unit.
//   - The reviewer needs both cohort diagnostics and the consolidated report, not a mean of PFs.
//
// Implementation:
//   - Stage 1: generate settled cents with distinct payoff profiles and deterministic size variation.
//   - Stage 2: compute the incumbent, candidate and pooled completed-cycle reports.
//   - Stage 3: show win rate beside exact profit/loss and PF, without claiming release eligibility.
//
// Complexity:
//   - Three calls over 20,000 total observations; O(n) caller-owned journal storage.
//
// AI-Hints:
//   - A high win rate can coexist with negative net PnL. Pool raw cycles, not cohort ratios.
func ExampleCompute_centAudit() {
	const cyclesPerRelease = 5_000
	// Keep fixture construction in the example so it is independently runnable.
	buildCohort := func(pattern []int64) []int64 {
		const sizeVariants = 3
		trades := make([]int64, cyclesPerRelease)
		for i := range trades {
			size := int64(1 + (i/len(pattern))%sizeVariants)
			trades[i] = pattern[i%len(pattern)] * size // Bounded synthetic size variation.
		}
		return trades
	}
	incumbent := buildCohort([]int64{7200, -3600, 0, 5500, -2100, 3900, -1800, -6600, 2600, -1500})
	candidate := buildCohort([]int64{1800, 2100, 1500, 2000, -12500, 0, 1600, 1900, -4200, 1700})
	pooled := make([]int64, 0, len(incumbent)+len(candidate))
	pooled = append(pooled, incumbent...)
	pooled = append(pooled, candidate...)
	ctx := context.Background()
	for _, cohort := range []struct {
		label  string
		trades []int64
	}{{"incumbent", incumbent}, {"candidate", candidate}, {"pooled", pooled}} {
		r, err := profitfactor.Compute(ctx, cohort.trades)
		if err != nil {
			fmt.Println(cohort.label, err)
			return
		}
		if !r.Valid {
			fmt.Println(cohort.label, r.Reason)
			return
		}
		// The denominator includes flat completed cycles; this is an explicit caller policy.
		winPercent := 100 * float64(r.Wins) / float64(len(cohort.trades))
		fmt.Printf("%s n=%d win=%.1f%% profit=%s loss=%s PF=%.4f\n", cohort.label, len(cohort.trades), winPercent, r.GrossProfitUnits, r.GrossLossUnits, r.Value)
	}
	// Output:
	// incumbent n=5000 win=40.0% profit=19180800 loss=15584400 PF=1.2308
	// candidate n=5000 win=70.0% profit=12587400 loss=16683300 PF=0.7545
	// pooled n=10000 win=55.0% profit=31768200 loss=32267700 PF=0.9845
}

// ExampleCompute_satoshiAudit reconciles a high-volume synthetic BTC settlement journal.
// The accounting comparison remains in exact satoshis even though the report ratio is binary64.
//
// Scenario:
//   - A multi-venue arbitrage ledger supplies 12,000 completed cycles after all costs.
//   - The independent settlement report gives the realized balance change, excluding transfers and open marks.
//
// Implementation:
//   - Stage 1: build deterministic variable-size settled cycles in satoshis.
//   - Stage 2: compute exact monetary totals and a dimensionless PF.
//   - Stage 3: parse the decimal strings, subtract exactly and reconcile with the settlement delta.
//
// AI-Hints:
//   - Never reconstruct the settlement balance from PF or mix BTC units with fiat cents.
func ExampleCompute_satoshiAudit() {
	const (
		closedCycles = 12_000
		sizeVariants = 3
	)
	pattern := []int64{120_000_000, -80_000_000, 30_000_000, -20_000_000, 0, 0}
	trades := make([]int64, closedCycles)
	for i := range trades {
		// Change settlement sizes once per complete pattern; amounts stay in satoshis.
		size := int64(1 + (i/len(pattern))%sizeVariants)
		trades[i] = pattern[i%len(pattern)] * size
	}
	// An independently specified expected realized change for this engineered fixture.
	const settlementDelta = "199950000000"
	r, err := profitfactor.Compute(context.Background(), trades)
	if err != nil {
		fmt.Println("report:", err)
		return
	}
	if !r.Valid {
		fmt.Println("undefined:", r.Reason)
		return
	}
	// Canonical strings are parsed without narrowing to int64 or float64.
	profit, profitOK := new(big.Int).SetString(r.GrossProfitUnits, 10)
	loss, lossOK := new(big.Int).SetString(r.GrossLossUnits, 10)
	if !profitOK || !lossOK {
		fmt.Println("invalid monetary fields")
		return
	}
	net := new(big.Int).Sub(profit, loss).String()
	fmt.Printf("closed=%d PF=%.2f profit_sat=%s loss_sat=%s\n", len(trades), r.Value, r.GrossProfitUnits, r.GrossLossUnits)
	fmt.Printf("realized_delta_sat=%s reconciled=%t\n", net, net == settlementDelta)
	// Output:
	// closed=12000 PF=1.50 profit_sat=599850000000 loss_sat=399900000000
	// realized_delta_sat=199950000000 reconciled=true
}

// ExampleCompute_noLosses implements a report-publication gate for a monitoring service.
// A missing sample, a loss-free sample and a valid zero must be handled differently.
//
// Scenario:
//   - A reconciliation dashboard has four independent windows, including a missing import.
//   - A caller-owned minimum sample rule is separate from the mathematical Valid flag.
//
// Implementation:
//   - Stage 1: construct independent already-closed windows; no data is fabricated for missing input.
//   - Stage 2: compute each window and classify failures before inspecting analytical state.
//   - Stage 3: publish NA for undefined ratios and a numeric zero for a fully losing window.
//
// AI-Hints:
//   - No-loss is not infinite performance; minimum-history rules must not change Compute semantics.
func ExampleCompute_noLosses() {
	const minClosedCycles = 12 // Illustrative dashboard policy, not a library default.
	for _, window := range []struct {
		label  string
		trades []int64
	}{
		{"missing", nil},
		{"loss_free", []int64{100, 0, 250, 50, 0, 0, 200, 100, 0, 50, 200, 50}},
		{"flat", make([]int64, minClosedCycles)},
		{"loss_only", []int64{-100, -200, -150, -50, -300, -100, -200, -150, -50, -300, -100, -200}},
	} {
		r, err := profitfactor.Compute(context.Background(), window.trades)
		if err != nil {
			fmt.Println(window.label, err)
			return
		}
		closed := r.Wins + r.Losses + r.Flat
		if !r.Valid {
			fmt.Printf("%s n=%d PF=NA reason=%s\n", window.label, closed, r.Reason)
			continue
		}
		fmt.Printf("%s n=%d PF=%.2f sample_policy=%t\n", window.label, closed, r.Value, closed >= minClosedCycles)
	}
	// Output:
	// missing n=0 PF=NA reason=no_trades
	// loss_free n=12 PF=NA reason=no_losses
	// flat n=12 PF=NA reason=no_losses
	// loss_only n=12 PF=0.00 sample_policy=true
}

// ExampleCompute_extremeUnits validates a fixed-point migration at the int64 boundary.
// The rounded coefficient can equal one while the exact audit balance remains negative.
//
// Scenario:
//   - A ledger migration deliberately exercises extreme signed records and totals beyond uint64.
//   - The reconciliation service must decide exact break-even without relying on rounded PF.
//
// Implementation:
//   - Stage 1: construct a bounded synthetic stress fixture with both signed extremes.
//   - Stage 2: compute the report and preserve the exact decimal amounts.
//   - Stage 3: compare and subtract the exact integers for the audit decision.
//
// AI-Hints:
//   - Value == 1 is not proof of exact break-even; never negate MinInt64 in int64 arithmetic.
func ExampleCompute_extremeUnits() {
	trades := []int64{math.MaxInt64, math.MinInt64, math.MaxInt64, math.MinInt64, math.MaxInt64, math.MinInt64, 0}
	r, err := profitfactor.Compute(context.Background(), trades)
	if err != nil {
		fmt.Println("report:", err)
		return
	}
	if !r.Valid {
		fmt.Println("undefined:", r.Reason)
		return
	}
	// Canonical strings are parsed without narrowing to int64 or float64.
	profit, profitOK := new(big.Int).SetString(r.GrossProfitUnits, 10)
	loss, lossOK := new(big.Int).SetString(r.GrossLossUnits, 10)
	if !profitOK || !lossOK {
		fmt.Println("invalid monetary fields")
		return
	}
	fmt.Printf("exact profit=%s exact loss=%s\n", r.GrossProfitUnits, r.GrossLossUnits)
	fmt.Printf("rounded_PF=%.17g exact_break_even=%t net_units=%s\n", r.Value, profit.Cmp(loss) == 0, new(big.Int).Sub(profit, loss).String())
	// Output:
	// exact profit=27670116110564327421 exact loss=27670116110564327424
	// rounded_PF=1 exact_break_even=false net_units=-3
}
