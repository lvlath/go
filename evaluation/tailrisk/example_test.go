// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test demonstrates operational decisions using exact empirical evidence.
// All observations are engineered, unit-consistent examples, not private or live records.
package tailrisk_test

import (
	"context"
	"fmt"
	"math"
	"math/big"

	"github.com/lvlath/go/evaluation/tailrisk"
)

// ExampleCompute_stockout compares two fixed replenishment policies on the same
// 24 weekly demand observations. It measures adverse operating cost, not demand itself.
//
// Scenario:
//   - A hospital supply depot commits stock before each week; shortages require
//     expedited procurement, while unused items incur a holding charge.
//   - The identical demand observations replay both policies so the comparison
//     does not conflate a stock change with a different demand cohort.
//
// Process:
//   - Convert shortages and surplus into nonnegative USD cents per week.
//   - Compute the exact 90% tail for each policy, retaining fractional mass.
//   - Compare exact ES against a predeclared review threshold, not rounded dollars.
//
// Use case: identify which historical policy merits further inventory testing.
// This is an engineered replay, not a forecast or optimized reorder decision.
// Complexity: O(n log n) time and 16n workspace bytes per policy, plus O(n) preparation.
func ExampleCompute_stockout() {
	const (
		shortageCost = int64(800)   // USD cents per expedited unit.
		holdingCost  = int64(100)   // USD cents per unused unit per week.
		reviewLimit  = int64(20000) // Illustrative, predeclared tail-cost limit.
	)
	// One demand count per complete week, including two repeated surges.
	demand := []int64{98, 115, 123, 91, 110, 136, 108, 142, 116, 105, 121, 153,
		97, 120, 131, 108, 143, 117, 152, 100, 138, 170, 170, 126}
	level := tailrisk.Level{Numerator: 9, Denominator: 10}
	for _, stock := range []int64{120, 145} {
		// Prepare each policy on the same chronological rows. All fixture products fit int64.
		losses := make([]int64, len(demand))
		shortageWeeks := 0
		for i, units := range demand {
			if units > stock {
				shortageWeeks++
				losses[i] = (units - stock) * shortageCost
			} else {
				losses[i] = (stock - units) * holdingCost
			}
		}
		r, err := tailrisk.Compute(context.Background(), losses, level)
		if err != nil || !r.Defined {
			fmt.Println("unavailable:", err)
			return
		}
		// Decode exact ES; compare in cents rather than using rounded display values.
		es, ok := new(big.Rat).SetString(r.ESNumerator + "/" + r.ESDenominator)
		if !ok {
			fmt.Println("invalid ES evidence")
			return
		}
		fmt.Printf("stock=%d weeks=%d shortage-weeks=%d VaR=%d cents ES=%s/%s cents tail=%s/%d boundary=%s/%d within-review-limit=%t\n",
			stock, r.N, shortageWeeks, r.VaR, r.ESNumerator, r.ESDenominator,
			r.TailMass, r.Level.Denominator, r.BoundaryMass, r.Level.Denominator,
			es.Cmp(big.NewRat(reviewLimit, 1)) <= 0)
	}
	// Output:
	// stock=120 weeks=24 shortage-weeks=12 VaR=26400 cents ES=113200/3 cents tail=24/10 boundary=4/10 within-review-limit=false
	// stock=145 weeks=24 shortage-weeks=4 VaR=6400 cents ES=53200/3 cents tail=24/10 boundary=4/10 within-review-limit=true
}

// ExampleCompute_insurance reports claim severity over a complete exposure cohort.
// It demonstrates why a zero VaR and a positive ES can both be correct.
//
// Scenario:
//   - A small equipment-insurance portfolio has 32 equally exposed policies
//     over the same completed contract period; one incurs a covered claim.
//   - No-claim contracts are genuine observed zeros, not missing records.
//
// Process:
//   - Retain every matured contract and compute the 95% report.
//   - Inspect the zero atom and its selected boundary mass.
//   - Contrast the full cohort with conditional claim-only severity, which is
//     a different population and cannot replace the exposure-level report.
//
// Use case: an offline underwriting review that preserves exposure denominators.
// Complexity: O(n log n) time and 16n workspace bytes for the full cohort.
func ExampleCompute_insurance() {
	// Engineered settled payouts in USD cents; one row per matured contract.
	claims := []int64{0, 0, 0, 0, 0, 0, 0, 0, 0, 480000, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	r, err := tailrisk.Compute95(context.Background(), claims)
	if err != nil || !r.Defined {
		fmt.Println("unavailable:", err)
		return
	}
	fmt.Printf("exposures=%d VaR=%d cents ES=%s/%s cents zero-ties=%d strict=%d tail=%s/%d boundary=%s/%d\n",
		r.N, r.VaR, r.ESNumerator, r.ESDenominator, r.Tied, r.StrictlyWorse,
		r.TailMass, r.Level.Denominator, r.BoundaryMass, r.Level.Denominator)
	// Conditional claim severity is intentionally reported separately, not substituted.
	positive := make([]int64, 0, r.StrictlyWorse)
	for _, payout := range claims {
		if payout > 0 {
			positive = append(positive, payout)
		}
	}
	conditional, err := tailrisk.Compute95(context.Background(), positive)
	if err != nil || !conditional.Defined {
		fmt.Println("claim-only unavailable:", err)
		return
	}
	fmt.Printf("claim-only N=%d ES=%s/%s cents (different cohort)\n", conditional.N, conditional.ESNumerator, conditional.ESDenominator)
	// Output:
	// exposures=32 VaR=0 cents ES=300000/1 cents zero-ties=31 strict=1 tail=32/20 boundary=12/20
	// claim-only N=1 ES=480000/1 cents (different cohort)
}

// ExampleCompute_profit contrasts an all-profit book with a book whose rare losses
// outweigh a high win rate. The source ledger uses net PnL, not signed loss.
//
// Scenario:
//   - Two engineered operating books have 16 fully settled cycles each, in USD cents.
//   - The first earns small positive amounts in every cycle. The second has
//     many wins but a few expensive losses after costs.
//
// Process:
//   - Convert PnL to signed loss only after a MinInt64 guard, retaining all rows.
//   - Report win count, net total, and exact 87.5% tail risk separately.
//   - Do not clamp a negative VaR or ES to zero.
//
// Use case: diagnose why a profitable fraction of cycles alone is not a risk measure.
// Complexity: O(n) preparation and O(n log n) time, with 16n work bytes per book.
func ExampleCompute_profit() {
	books := []struct {
		name string
		pnl  []int64
	}{
		{"all-profit", []int64{900, 800, 700, 600, 500, 400, 300, 200, 100, 800, 600, 400, 350, 250, 100, 900}},
		{"mixed", []int64{900, 800, 700, 600, 500, 400, 300, 200, 100, 800, 600, 400, 350, 250, -9000, -4500}},
	}
	level := tailrisk.Level{Numerator: 7, Denominator: 8}
	for _, book := range books {
		losses := make([]int64, len(book.pnl))
		wins, net := 0, int64(0)
		for i, pnl := range book.pnl {
			// Never negate a signed minimum; the fixture net sums are bounded.
			if pnl == math.MinInt64 {
				fmt.Println("loss conversion overflow")
				return
			}
			losses[i] = -pnl
			net += pnl
			if pnl > 0 {
				wins++
			}
		}
		r, err := tailrisk.Compute(context.Background(), losses, level)
		if err != nil || !r.Defined {
			fmt.Println("unavailable:", err)
			return
		}
		fmt.Printf("%s wins=%d/%d net=%d cents VaR=%d cents ES=%s/%s cents\n",
			book.name, wins, r.N, net, r.VaR, r.ESNumerator, r.ESDenominator)
	}
	// Output:
	// all-profit wins=16/16 net=7900 cents VaR=-200 cents ES=-100/1 cents
	// mixed wins=14/16 net=-6600 cents VaR=-100 cents ES=6750/1 cents
}

// ExampleCompute_money compares an exact fractional micro-USDT loss with an
// integer review limit. Rounded currency display is intentionally separate.
//
// Scenario:
//   - A reconciled execution audit contains 24 settled loss observations in
//     micro-USDT after fees, including profits and a few large adverse fills.
//   - The reviewer records the full 95% ES and tests a fixed monetary limit
//     without rounding to cents or integer micro-units first.
//
// Use case: an auditable offline monetary comparison; the threshold does not
// authorize orders, and 1.2 effective tail observations are not sufficient for
// an automated budget change.
// Complexity: O(n log n) time, 16n work bytes, bounded rational formatting.
func ExampleCompute_money() {
	const (
		microPerUSDT = 1000000
		reviewLimit  = int64(1400001)
	)
	losses := []int64{-300000, 0, 10000, 20000, 10000, 40000, 50000, 100000,
		200000, 300000, -180000, -90000, 40000, 80000, 0, 65000, -150000, 70000,
		100000, 250000, 310000, 450000, 900002, 1500001}
	r, err := tailrisk.Compute95(context.Background(), losses)
	if err != nil || !r.Defined {
		fmt.Println("unavailable:", err)
		return
	}
	exact, ok := new(big.Rat).SetString(r.ESNumerator + "/" + r.ESDenominator)
	if !ok {
		fmt.Println("invalid ES evidence")
		return
	}
	// Use exact micro-units for a threshold; the decimal is merely presentation.
	fmt.Printf("N=%d VaR=%d micro-USDT exact-ES=%s/%s micro-USDT tail=%s/%d\n",
		r.N, r.VaR, r.ESNumerator, r.ESDenominator, r.TailMass, r.Level.Denominator)
	fmt.Printf("display-ES=%.6f USDT limit=%d micro-USDT exact-exceeds=%t\n",
		r.ES/microPerUSDT, reviewLimit, exact.Cmp(big.NewRat(reviewLimit, 1)) > 0)
	// Output:
	// N=24 VaR=900002 micro-USDT exact-ES=8400007/6 micro-USDT tail=24/20
	// display-ES=1.400001 USDT limit=1400001 micro-USDT exact-exceeds=true
}

// ExampleCompute_levels compares two reporting levels on a fixed daily-loss cohort.
// A separate external mass floor illustrates why numerical definition is not admission.
//
// Scenario:
//   - A treasury reviewer observes 40 complete daily capital changes in USD cents.
//     Gains are negative losses, and days without exposure are observed zeros.
//   - The same cohort is reported at 95% and 99%, with an illustrative minimum
//     two-observation tail-mass review floor fixed before inspecting results.
//
// Process:
//   - Use the full-report presets, then decode observation mass from exact integers.
//   - Show VaR, exact ES and boundary mass; report floor compliance separately.
//   - Demonstrate scalar projections for a display-only consumer without confusing
//     them with a cheaper kernel or a substitute for evidence.
//
// Complexity: O(n log n) time and 16n workspace bytes for each independent call.
func ExampleCompute_levels() {
	const minimumTail = 2 // Illustrative screening floor, not a sufficiency theorem.
	losses := []int64{-500, -300, 0, 0, 100, 200, 300, 400, 500, 600,
		1000, 1000, -600, -200, 0, 100, 300, 350, 450, 600,
		-1000, -400, 50, 100, 300, 800, 850, 900, 1200, 1500,
		-150, 200, 350, 400, 500, 700, 1500, 2200, 2200, 4500}
	for _, report := range []func(context.Context, []int64) (tailrisk.Result, error){tailrisk.Compute95, tailrisk.Compute99} {
		r, err := report(context.Background(), losses)
		if err != nil || !r.Defined {
			fmt.Println("unavailable:", err)
			return
		}
		// Interpret TailMass in observation units using the reduced denominator.
		mass, ok := new(big.Rat).SetString(r.TailMass + "/" + fmt.Sprint(r.Level.Denominator))
		if !ok {
			fmt.Println("invalid tail evidence")
			return
		}
		fmt.Printf("alpha=%d/%d N=%d VaR=%d cents ES=%s/%s cents tail=%s/%d boundary=%s/%d mass-floor=%t\n",
			r.Level.Numerator, r.Level.Denominator, r.N, r.VaR, r.ESNumerator, r.ESDenominator,
			r.TailMass, r.Level.Denominator, r.BoundaryMass, r.Level.Denominator,
			mass.Cmp(big.NewRat(minimumTail, 1)) >= 0)
	}
	// A separate display consumer may request just one projection; errors and
	// definition still matter. Request the full report if both values are needed.
	level := tailrisk.Level{Numerator: 19, Denominator: 20}
	v, vOK, err := tailrisk.ComputeVaR(context.Background(), losses, level)
	if err != nil || !vOK {
		fmt.Println("VaR unavailable:", err)
		return
	}
	es, esOK, err := tailrisk.ComputeRoundedES(context.Background(), losses, level)
	if err != nil || !esOK {
		fmt.Println("ES unavailable:", err)
		return
	}
	fmt.Printf("display-only VaR=%d ES=%.0f cents\n", v, es)
	// Output:
	// alpha=19/20 N=40 VaR=2200 cents ES=3350/1 cents tail=40/20 boundary=20/20 mass-floor=true
	// alpha=99/100 N=40 VaR=4500 cents ES=4500/1 cents tail=40/100 boundary=40/100 mass-floor=false
	// display-only VaR=2200 ES=3350 cents
}
