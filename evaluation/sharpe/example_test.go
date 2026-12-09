// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe_test demonstrates risk reporting with explicitly aligned returns.
// Offline scenarios distinguish synthetic investment returns from observed rate quotes.
package sharpe_test

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/lvlath/go/evaluation/sharpe"
)

// ExampleCompute_dailyStrategy demonstrates an annualized daily strategy review.
//
// Scenario:
//   - A risk committee compares two implementations of one strategy over the same 252 admitted sessions.
//   - The ledger contains market stress, rebounds, different turnover costs and an explicit funding accrual.
//   - The illustrative SOFR-like rate schedule is synthetic; no exchange history or realized fills are claimed.
//
// Process:
//   - Build paired net returns and funding fractions with the caller's ACT/360 day counts.
//   - Use sample standard deviation and the explicit 252-observation reporting convention.
//   - Print both estimates and their observation counts; select a candidate for further audit, not execution.
//
// Complexity: O(n) arithmetic steps and bounded kernel workspace per strategy; fixtures are O(n).
// AI-Hints: cost adjustment and day-count rules belong upstream; K does not convert annual rate quotes.
func ExampleCompute_dailyStrategy() {
	baseline, candidate, funding := dailyStrategyFixture()
	ctx := context.Background()
	const periodsPerYear = 252
	var bestName string
	var bestAnnual float64
	for _, strategy := range []struct {
		name    string
		returns []float64
	}{{"baseline", baseline}, {"candidate", candidate}} {
		result, err := sharpe.Compute(ctx, strategy.returns, funding, sharpe.Options{DDOF: sharpe.DDOFSample, PeriodsPerYear: periodsPerYear})
		if err != nil {
			fmt.Println("review failed:", err)
			return
		}
		if !result.AnnualizedValid {
			fmt.Printf("%s not scored: %s\n", strategy.name, result.Reason)
			return
		}
		fmt.Printf("%s n=%d per-period=%.4f annual=%.4f\n", strategy.name, result.Count, result.Value, result.Annualized)
		// Compare full scores; preserve the earlier report row on equality.
		if bestName == "" || result.Annualized > bestAnnual {
			bestName, bestAnnual = strategy.name, result.Annualized
		}
	}
	fmt.Printf("priority for independent review: %s (not a release decision)\n", bestName)
	fmt.Printf("report policy: ddof=%d K=%d %s; compare before release\n", sharpe.DDOFSample, periodsPerYear, sharpe.AnnualizationIIDScaling)
	// Output:
	// baseline n=252 per-period=0.0220 annual=0.3491
	// candidate n=252 per-period=0.0912 annual=1.4479
	// priority for independent review: candidate (not a release decision)
	// report policy: ddof=1 K=252 iid_scaling_assumed; compare before release
}

// ExampleCompute_flatYield demonstrates how a stale-price or cash-control feed is quarantined.
//
// Scenario:
//   - A treasury reconciliation feed delivers twelve exactly identical binary64 excess returns.
//   - Constant observations can indicate a legitimate cash control or stale marked prices.
//   - Neither is evidence of infinite risk-adjusted performance.
//
// Process: evaluate the full input, check nil error separately from validity, and mark the row
// as unavailable in the ranking instead of mapping it to a numerical zero or infinity.
// Complexity: O(n) arithmetic steps, bounded workspace; no input rewriting.
// AI-Hints: investigate source freshness independently; zero_variance alone cannot diagnose stale prices.
func ExampleCompute_flatYield() {
	funding := make([]float64, 12)
	for i := range funding {
		funding[i] = math.Ldexp(1, -10)
	} // Exact common funding and zero excess for the control.
	result, err := sharpe.ComputeSample(context.Background(), funding, funding, 12)
	if err != nil {
		fmt.Println("calculation failed:", err)
		return
	}
	if !result.Valid {
		fmt.Printf("cash-control n=%d score=NA reason=%s annual-ready=%t\n", result.Count, result.Reason, result.AnnualizedValid)
	}
	fmt.Println("action: exclude from numeric ranking; reconcile feed and valuation policy")
	// Output:
	// cash-control n=12 score=NA reason=zero_variance annual-ready=false
	// action: exclude from numeric ranking; reconcile feed and valuation policy
}

// ExampleCompute_monthlyFunds demonstrates comparable-horizon manager screening.
//
// Scenario:
//   - Ten mandates report net monthly returns; eight strategies have a full 2025 history,
//     one is a cash control, and one launched in December.
//   - The benchmark uses observed FEDFUNDS monthly average rates (Federal Reserve Board, H.15),
//     converted externally to a simple ACT/360 proxy; fund returns are illustrative, not actual fund performance.
//
// Process:
//   - Match all complete rows to the same funding vector and retain the late launch's own December observation.
//   - Request sample Sharpe and K=12, preserve invalid reasons and exclude noncomparable rows.
//   - Sort eligible scores by full precision with a stable name tie-break; print rounded report values only.
//
// Complexity: O(f*n) bounded-width kernel work plus O(f log f) ranking and O(f+n) report storage.
// AI-Hints: never sort undefined rows by their zero payload, or rank differently sampled horizons together.
func ExampleCompute_monthlyFunds() {
	ctx := context.Background()
	funding := monthlyFundingProxy()
	type scoredFund struct {
		name   string
		result *sharpe.Result
	}
	ranked := make([]scoredFund, 0, 10)
	for _, fund := range monthlyFundFixture() {
		r, alignedFunding, err := matchedMonthlyPairs(fund, funding)
		if err != nil {
			fmt.Println("ledger admission:", err)
			return
		}
		result, err := sharpe.ComputeSample(ctx, r, alignedFunding, 12)
		if err != nil {
			fmt.Printf("%s error: %v\n", fund.name, err)
			return
		}
		if !result.AnnualizedValid {
			fmt.Printf("%s n=%d excluded=%s\n", fund.name, result.Count, result.Reason)
			continue
		}
		if result.Count != len(funding) {
			fmt.Printf("%s excluded=incomplete horizon\n", fund.name)
			continue
		}
		ranked = append(ranked, scoredFund{fund.name, result})
	}
	slices.SortFunc(ranked, func(a, b scoredFund) int {
		if order := cmp.Compare(b.result.Annualized, a.result.Annualized); order != 0 {
			return order
		}
		return cmp.Compare(a.name, b.name)
	})
	fmt.Println("2025 illustrative manager screen;", sharpe.AnnualizationIIDScaling)
	for i, fund := range ranked {
		fmt.Printf("%d. %s n=%d annual=%.4f\n", i+1, fund.name, fund.result.Count, fund.result.Annualized)
	}
	// Output:
	// Cash control n=12 excluded=zero_variance
	// Late launch n=1 excluded=insufficient
	// 2025 illustrative manager screen; iid_scaling_assumed
	// 1. Short duration n=12 annual=5.8201
	// 2. Market neutral n=12 annual=1.8460
	// 3. Global equity n=12 annual=1.0884
	// 4. Defensive equity n=12 annual=1.0411
	// 5. Trend following n=12 annual=0.8643
	// 6. Managed futures n=12 annual=0.6630
	// 7. Credit carry n=12 annual=0.3621
	// 8. High turnover n=12 annual=-3.1577
}

// ExampleCompute_insufficient demonstrates admission of a newly onboarded mandate.
//
// Scenario: the first completed reporting period is present, but the risk engine
// requires a matched pair and must distinguish unavailable history from damaged data.
// Process: publish NA for the valid one-row batch, reject a missing funding row with
// errors.Is, and show that an observed NaN is an error rather than insufficient history.
// Complexity: O(n) scan including short inputs; no fabricated observations.
func ExampleCompute_insufficient() {
	ctx := context.Background()
	returns := []float64{.0064}
	result, err := sharpe.ComputeDefault(ctx, returns, []float64{.0033})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("onboarding n=%d ready=%t reason=%s\n", result.Count, result.Valid, result.Reason)
	missing, err := sharpe.ComputeDefault(ctx, returns, nil)
	fmt.Printf("missing funding: shape-error=%t nil-result=%t\n", errors.Is(err, sharpe.ErrShape), missing.IsNil())
	invalid, err := sharpe.ComputeDefault(ctx, []float64{math.NaN()}, []float64{.0033})
	fmt.Printf("broken mark: nonfinite-error=%t nil-result=%t\n", errors.Is(err, sharpe.ErrNonFinite), invalid.IsNil())
	// Output:
	// onboarding n=1 ready=false reason=insufficient
	// missing funding: shape-error=true nil-result=true
	// broken mark: nonfinite-error=true nil-result=true
}

// ExampleCompute_population demonstrates a retrospective stress-scenario comparison.
//
// Scenario:
//   - An internal audit has a fixed catalogue of twelve equally weighted scenario returns.
//   - Population SD describes that complete catalogue; sample SD is a distinct estimator convention.
//   - These scenarios are not sequential calendar observations and cannot justify annualization.
//
// Process: evaluate the same explicit excess data under both denominators; retain K=0,
// compare the values, and keep the output convention in the evidence record.
// Complexity: two O(n) scans, each with bounded exact workspace.
// AI-Hints: don't interpret a scenario ensemble as IID monthly returns or annualize its score.
func ExampleCompute_population() {
	returns := []float64{.012, -.018, .009, .025, -.032, .014, .006, .001, .021, -.004, .017, .003}
	funding := make([]float64, len(returns))
	for i := range funding {
		funding[i] = .002
	}
	ctx := context.Background()
	population, err := sharpe.ComputePopulation(ctx, returns, funding, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	sample, err := sharpe.ComputeSample(ctx, returns, funding, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("catalogue n=%d population=%.4f sample=%.4f\n", population.Count, population.Value, sample.Value)
	fmt.Printf("defined=%t/%t annualized=%t/%t\n", population.Valid, sample.Valid, population.AnnualizedValid, sample.AnnualizedValid)
	// Output:
	// catalogue n=12 population=0.1596 sample=0.1528
	// defined=true/true annualized=false/false
}
