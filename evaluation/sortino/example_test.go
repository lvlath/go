// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test demonstrates offline, executable risk-reporting workflows.
// Financial simulations are labeled as such; the CPI example uses published BLS
// observations. No scenario claims an executable trade, audited fund performance
// or a guarantee of future returns. All data are fixed for reproducible GoDoc.
package sortino_test

import (
	"context"
	"errors"
	"fmt"

	"github.com/lvlath/go/evaluation/sortino"
)

// ExampleCompute_shortVolatility audits the economic effect of buying tail protection
// for an options premium-selling sleeve, using matched net monthly collateral returns.
//
// Scenario (medium+):
//   - A risk committee compares unhedged and hedged books over the same twelve settlements.
//   - Each row records collected premium, option payout, execution costs, hedge premium,
//     hedge receipt and a minimum monthly collateral return in basis points (bp).
//   - August models a volatility shock; the hedge reduces that loss but has recurring carry.
//   - The committee needs the magnitude of below-hurdle returns, not merely the win rate.
//
// Process:
//   - Convert net ledger flows to fractions of identical hypothetical collateral per month.
//   - Feed the same funding hurdle into both the numerator and lower moment through Compute.
//   - Publish counts, worst hurdle shortfall and both valid scores for each sleeve.
//
// Consumption:
//   - A higher observed score warrants further review, not automatic risk-limit approval.
//   - Inspect path-dependent losses, liquidity, margin and option tail stress separately.
//   - Store the explicit monthly K and scaling convention; short-volatility returns may be dependent.
//
// Data: engineered settlement ledger, not exchange or fund history. The fixed collateral
// assumption makes the basis-point arithmetic interpretable; cashflows and leverage changes
// require caller-side normalization. Complexity: O(n) ledger preparation and two O(n)
// batch evaluations; O(n) caller-owned inputs, O(1) additional workspace per Compute.
func ExampleCompute_shortVolatility() {
	const (
		basisPointsPerUnit = 10000.0
		monthsPerYear      = 12
	)
	// Every ledger row represents one completed month on the same collateral basis.
	ledger := []struct {
		premium, payout, fees, hedgeCost, hedgeReceipt, hurdle int
	}{
		{105, 22, 9, 18, 0, 30},     // Jan
		{112, 34, 10, 19, 0, 31},    // Feb
		{98, 45, 9, 20, 4, 32},      // Mar
		{125, 30, 11, 21, 0, 33},    // Apr
		{117, 62, 10, 19, 10, 34},   // May
		{106, 40, 9, 18, 0, 33},     // Jun
		{121, 52, 10, 20, 0, 32},    // Jul
		{113, 610, 16, 23, 465, 31}, // Aug: large payout and hedge receipt
		{115, 38, 9, 19, 0, 30},     // Sep
		{108, 55, 11, 20, 5, 29},    // Oct
		{124, 47, 10, 21, 0, 30},    // Nov
		{118, 33, 9, 18, 0, 31},     // Dec
	}
	// Prepare aligned inputs once; the risk kernel neither infers nor rounds away MAR.
	unhedged, hedged, target := make([]float64, len(ledger)), make([]float64, len(ledger)), make([]float64, len(ledger))
	for i, row := range ledger {
		net := row.premium - row.payout - row.fees // Ledger P&L before buying protection.
		unhedged[i] = float64(net) / basisPointsPerUnit
		hedged[i] = float64(net-row.hedgeCost+row.hedgeReceipt) / basisPointsPerUnit
		target[i] = float64(row.hurdle) / basisPointsPerUnit
	}
	ctx := context.Background()
	for _, sleeve := range []struct {
		name    string
		returns []float64
	}{{"unhedged", unhedged}, {"hedged", hedged}} {
		// Caller diagnostics explain a score but are not an alternative Sortino implementation.
		shortfalls, worst := 0, 0.0
		for i, value := range sleeve.returns {
			excess := value - target[i]
			if excess < 0 {
				shortfalls++
				worst = min(worst, excess)
			}
		}
		// Both books use the same target vector and the explicit monthly reporting convention.
		result, err := sortino.Compute(ctx, sleeve.returns, target, sortino.Options{PeriodsPerYear: monthsPerYear})
		if err != nil {
			fmt.Println(sleeve.name, "error:", err)
			return
		}
		if !result.Valid || !result.AnnualizedValid {
			fmt.Println(sleeve.name, "not comparable:", result.Reason)
			return
		}
		fmt.Printf("%s months=%d shortfalls=%d worst=%.2f%% period=%.4f annual=%.4f\n",
			sleeve.name, result.Count, shortfalls, worst*100, result.Value, result.Annualized)
	}
	fmt.Printf("scaling=%s K=%d\n", sortino.AnnualizationIIDScaling, monthsPerYear)
	// Output:
	// unhedged months=12 shortfalls=1 worst=-5.44% period=-0.1088 annual=-0.3768
	// hedged months=12 shortfalls=3 worst=-1.02% period=0.1216 annual=0.4212
	// scaling=iid_scaling_assumed K=12
}

// ExampleCompute_floatingInflation evaluates a purchasing-power mandate against
// actual monthly U.S. consumer price inflation instead of a fixed nominal hurdle.
//
// Scenario (medium+):
//   - An investment committee reviews a hypothetical income sleeve after year-end 2024.
//   - The mandate compares net nominal returns with realized CPI-U changes and a
//     separate budgeted 0.4% monthly hurdle. These are different economic questions.
//   - CPI changes are known only after their releases; this is a retrospective audit,
//     not a decision made at the beginning of each month or an inflation forecast.
//
// Source:
//   - U.S. Bureau of Labor Statistics, all items, U.S. city average, CPI-U,
//     not seasonally adjusted, series CUUR0000SA0, Dec 2023 through Dec 2024.
//   - https://www.bls.gov/regions/mid-atlantic/data/consumerpriceindexhistorical_us_table.htm
//   - The 13 published index levels yield 12 complete adjacent monthly changes.
//   - Portfolio returns and the fixed budget hurdle are illustrative, not fund history.
//
// Process:
//   - Convert successive CPI levels to monthly fractions, retaining the first anchor.
//   - Compare the same return vector against two explicitly named targets.
//   - Consume independent validity flags and report observed shortfall counts and scores.
//
// AI-Hints:
//   - Do not use CPI index levels, year-over-year percentages, or annual quotes as MAR.
//   - Return minus inflation is an arithmetic excess, not exact compounded real return.
//   - Do not compress missing release months or treat the latest revision as historical availability.
//
// Complexity: O(n) input construction and two O(n) calls; O(n) caller storage.
func ExampleCompute_floatingInflation() {
	const (
		monthsPerYear = 12
		monthlyBudget = 0.004
	)
	// December 2023 is the anchor, not a thirteenth return observation.
	cpi := []float64{306.746, 308.417, 310.326, 312.332, 313.548, 314.069, 314.175,
		314.540, 314.796, 315.301, 315.664, 315.493, 315.605}
	// Illustrative net returns for January through December 2024, in fractions.
	returns := []float64{.004, .007, .0065, .003, .0055, .0045, .002, .005, .004, .0045, .0035, .005}
	// Require one predecessor for each month's inflation change, without invented observations.
	if len(cpi) != len(returns)+1 {
		fmt.Println("CPI history not aligned")
		return
	}
	inflation, budget := make([]float64, len(returns)), make([]float64, len(returns))
	for i := range returns {
		inflation[i] = (cpi[i+1] - cpi[i]) / cpi[i] // Adjacent published levels, not an annual quote.
		budget[i] = monthlyBudget                   // Explicit mandate policy, not a library default.
	}
	fmt.Printf("2024 CPI-U change=%.2f%%\n", (cpi[len(cpi)-1]/cpi[0]-1)*100)
	for _, mandate := range []struct {
		name   string
		target []float64
	}{{"realized CPI", inflation}, {"fixed budget", budget}} {
		shortfalls := 0
		for i, value := range returns {
			if value < mandate.target[i] {
				shortfalls++ // A positive nominal return may still miss the mandate.
			}
		}
		result, err := sortino.ComputeWithAnnualization(context.Background(), returns, mandate.target, monthsPerYear)
		if err != nil {
			fmt.Println(mandate.name, "error:", err)
			return
		}
		if !result.Valid || !result.AnnualizedValid {
			fmt.Println(mandate.name, "undefined:", result.Reason)
			return
		}
		fmt.Printf("%s months=%d shortfalls=%d period=%.4f annual=%.4f\n",
			mandate.name, result.Count, shortfalls, result.Value, result.Annualized)
	}
	// Output:
	// 2024 CPI-U change=2.89%
	// realized CPI months=12 shortfalls=2 period=4.4061 annual=15.2631
	// fixed budget months=12 shortfalls=3 period=0.8189 annual=2.8368
}

// ExampleCompute_equalMeanTailAudit compares manager mandates with equal aggregate
// arithmetic ledger excess but different shortfall concentration.
//
// Scenario (medium):
//   - A treasury allocator receives two anonymized illustrative twelve-month ledgers.
//   - Both have the same monthly hurdle schedule and the same total excess in bp.
//   - One spreads losses over four months; the other concentrates them in one shock.
//   - A mean-return or shortfall-frequency ranking alone cannot distinguish downside severity.
//
// Process:
//   - Construct nominal returns from integer-bp excess ledgers and the common MAR.
//   - Use ComputeDefault to avoid an unsupported serial-dependence assumption.
//   - Compare only defined scores, then send the higher observed score for due diligence.
//
// Data: engineered equal-sum ledgers, not actual managers. Equality is exact in the
// source integer bp; conversion to binary64 may round fractions. Complexity: O(n)
// caller preparation and per-manager evaluation; no additional kernel history.
func ExampleCompute_equalMeanTailAudit() {
	const basisPointsPerUnit = 10000.0
	marBP := []int{30, 31, 32, 33, 34, 33, 32, 31, 30, 29, 30, 31}
	target := make([]float64, len(marBP))
	for i, bp := range marBP {
		target[i] = float64(bp) / basisPointsPerUnit
	}
	profiles := []struct {
		name   string
		excess []int
	}{
		{"distributed", []int{-65, -45, -50, -40, 105, 95, 115, 80, 125, 90, 100, 110}},
		{"concentrated", []int{-200, 0, 0, 0, 105, 95, 115, 80, 125, 90, 100, 110}},
	}
	var best *sortino.Result
	bestName := ""
	for _, profile := range profiles {
		if len(profile.excess) != len(target) {
			fmt.Println("unaligned manager ledger")
			return
		}
		// Build nominal returns, retaining the common target as a distinct input.
		returns := make([]float64, len(target))
		totalBP, shortfalls := 0, 0
		for i, bp := range profile.excess {
			returns[i] = float64(marBP[i]+bp) / basisPointsPerUnit
			totalBP += bp // Exact sum in ledger units, not a compounded return.
			if bp < 0 {
				shortfalls++
			}
		}
		result, err := sortino.ComputeDefault(context.Background(), returns, target)
		if err != nil {
			fmt.Println(profile.name, "error:", err)
			return
		}
		if !result.Valid {
			fmt.Println(profile.name, "excluded:", result.Reason)
			continue
		}
		fmt.Printf("%s months=%d excess=%dbp shortfalls=%d sortino=%.4f annual-valid=%t\n",
			profile.name, result.Count, totalBP, shortfalls, result.Value, result.AnnualizedValid)
		// Compare only valid scores; a strict improvement keeps the first candidate on ties.
		if best == nil || result.Value > best.Value {
			best, bestName = result, profile.name
		}
	}
	if best != nil {
		fmt.Println("due-diligence candidate:", bestName)
	}
	// Output:
	// distributed months=12 excess=620bp shortfalls=4 sortino=1.7593 annual-valid=false
	// concentrated months=12 excess=620bp shortfalls=1 sortino=0.8949 annual-valid=false
	// due-diligence candidate: distributed
}

// ExampleCompute_zeroDownside prevents undefined spread-strategy scores from
// entering an automated allocation report as infinite or measured-zero rankings.
//
// Scenario (special): a simulated market-neutral spread book has twelve settled
// days with no below-hurdle net return; a later settlement includes a funding and
// execution shock. The initial window does not prove absence of tail risk.
//
// Process:
//   - Use admitted post-cost daily fractions and the actual daily hurdle separately.
//   - Exclude zero_downside from numeric ranking; keep its reason and observation count.
//   - Append a new completed stress settlement and explicitly recompute the larger batch.
//   - Continue to omit annualization because the daily observations may be dependent.
//
// Complexity: O(n) caller-owned batch construction and recomputation; no stream,
// hidden rolling window or retained library state.
func ExampleCompute_zeroDownside() {
	const basisPointsPerUnit = 10000.0
	netBP := []int{1, 2, 3, 1, 2, 2, 1, 3, 1, 2, 1, 2, -9}
	hurdleBP := []int{1, 1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 1, 2}
	returns, target := make([]float64, len(netBP)), make([]float64, len(hurdleBP))
	for i, bp := range netBP {
		returns[i] = float64(bp) / basisPointsPerUnit
		target[i] = float64(hurdleBP[i]) / basisPointsPerUnit
	}
	// Each report consumes only its admitted prefix; day 13 is not read by day 12.
	for _, count := range []int{len(returns) - 1, len(returns)} {
		result, err := sortino.ComputeDefault(context.Background(), returns[:count], target[:count])
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if !result.Valid {
			fmt.Printf("days=%d excluded=%s annual-valid=%t\n", result.Count, result.Reason, result.AnnualizedValid)
			continue // No substitution of infinity or zero as a ranking value.
		}
		fmt.Printf("days=%d observed-sortino=%.4f annual-valid=%t\n", result.Count, result.Value, result.AnnualizedValid)
	}
	// Output:
	// days=12 excluded=zero_downside annual-valid=false
	// days=13 observed-sortino=-0.1261 annual-valid=false
}

// ExampleCompute_onboarding distinguishes mathematical readiness from an external
// minimum-history policy during the migration of a monthly portfolio report.
//
// Scenario (special): a new reporting mandate starts with no admitted data. The
// first close misses MAR, and a later complete twelve-month history becomes eligible
// for a risk report. A missing benchmark record must abort, not silently become zero.
//
// Process:
//   - Check the initial empty summary and the one-negative-observation result.
//   - Enforce a caller-defined twelve-month release gate independently of Valid.
//   - Reject an incomplete benchmark vector with errors.Is before computing a complete report.
//
// Data: fixed illustrative monthly net returns. The history rule is a reporting
// policy, not a statistical confidence statement. Complexity: O(n) per recomputation;
// the library never retains an earlier batch.
func ExampleCompute_onboarding() {
	const minReportPeriods = 12
	ctx := context.Background()
	returns := []float64{-.015, .011, .006, .008, -.004, .009, .012, .005, .004, -.003, .010, .007}
	target := []float64{.003, .003, .003, .003, .003, .003, .003, .003, .003, .003, .003, .003}
	// Before the first close, nil slices are valid representations of an empty batch.
	empty, err := sortino.ComputeDefault(ctx, nil, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("before first close: %s count=%d\n", empty.Reason, empty.Count)
	// A singleton shortfall is mathematically defined, but does not satisfy the report gate.
	first, err := sortino.ComputeDefault(ctx, returns[:1], target[:1])
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if first.Valid {
		fmt.Printf("first close: %.1f valid=%t release=%t\n", first.Value, first.Valid, first.Count >= minReportPeriods)
	}
	// An unavailable benchmark month invalidates alignment; never pad it with zero.
	incomplete, err := sortino.ComputeDefault(ctx, returns, target[:len(target)-1])
	if !errors.Is(err, sortino.ErrShape) || incomplete != nil {
		fmt.Println("unexpected alignment outcome:", err)
		return
	}
	fmt.Println("incomplete benchmark: rejected")
	// Recompute once the complete benchmark has been admitted by the caller.
	complete, err := sortino.ComputeDefault(ctx, returns, target)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if complete.Valid && complete.Count >= minReportPeriods {
		fmt.Printf("report: months=%d sortino=%.4f release=true\n", complete.Count, complete.Value)
	}
	// Output:
	// before first close: insufficient count=0
	// first close: -1.0 valid=true release=false
	// incomplete benchmark: rejected
	// report: months=12 sortino=0.1998 release=true
}
