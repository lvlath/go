// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv_test demonstrates regular-grid research on engineered market data.
// No fixture represents an actual exchange feed or calibrated trading decision.
package rv_test

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/lvlath/go/econometrics/rv"
)

const (
	// fiveMinuteNS is the explicit closed-bar cadence used by these scenarios.
	fiveMinuteNS = int64(5 * time.Minute)
	// basisPointsPerFraction converts log-return basis points to decimal fractions.
	basisPointsPerFraction = 10_000
	// hourReturns counts twelve adjacent closed five-minute returns.
	hourReturns = 12
)

// exampleGrid converts engineered log-return basis points exactly once at admission.
// The origin is synthetic; a production adapter must use observed availability times.
// Inputs: bps are finite log returns in basis points, not simple returns.
// Returns: a detached regular grid with every interval explicitly marked observed.
// Complexity: O(n) time and output space; no resampling or inferred cadence.
func exampleGrid(bps []float64) []rv.Observation {
	rows := make([]rv.Observation, len(bps))
	for i, value := range bps {
		rows[i] = rv.Observation{
			EndNS:     int64(i+1) * fiveMinuteNS,
			LogReturn: value / basisPointsPerFraction,
			Valid:     true,
		}
	}
	return rows
}

// ExampleCompute_quiet demonstrates an hourly realized-volatility monitor for a
// treasury desk collecting a liquid FX-like five-minute price feed.
//
// Scenario:
//   - Two hours of closed log returns contain ordinary small quote movements.
//   - Risk monitoring consumes a trailing hour, not an annualized volatility.
//   - A 35-basis-point volatility budget is an illustrative external threshold.
//
// Process:
//   - Convert the explicitly engineered log-return basis points into fractions.
//   - Compute all windows, count observed ready rows and budget exceedances.
//   - Inspect the latest coordinate via Last without recomputing the grid.
//
// AI-Hints: this is observed log-return dispersion, not a forward risk guarantee.
func ExampleCompute_quiet() {
	rows := exampleGrid([]float64{
		5, -8, 3, -2, 9, -4, 7, -5, 2, 6, -3, 4,
		-6, 4, -9, 8, -2, 5, -7, 3, 6, -4, 2, -5,
	})
	result, err := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns})
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	const budgetBPS = 35.0
	ready, aboveBudget := 0, 0
	for _, point := range result.Points {
		// Do not let numerical warmup zeros dilute the readiness denominator.
		if point.Status != rv.Ready {
			continue
		}
		ready++
		if point.Volatility*basisPointsPerFraction > budgetBPS {
			aboveBudget++
		}
	}
	last, err := result.Last()
	if err != nil {
		fmt.Println("point:", err)
		return
	}
	fmt.Printf("treasury scheduled=%d ready=%d warmup=%d\n", len(rows), ready, len(rows)-ready)
	fmt.Printf("last_hour_volatility=%.2f bp budget=%.0f bp exceeded=%d\n", last.Volatility*basisPointsPerFraction, budgetBPS, aboveBudget)
	fmt.Printf("variance=%.9f bipower=%.9f excess=%.9f\n", last.Variance, last.Bipower, last.PositiveExcess)
	// Output:
	// treasury scheduled=24 ready=13 warmup=11
	// last_hour_volatility=19.10 bp budget=35 bp exceeded=0
	// variance=0.000003650 bipower=0.000004304 excess=0.000000000
}

// ExampleCompute_jump demonstrates incident triage after an isolated price shock
// in an engineered digital-asset feed, using the trailing realized evidence.
//
// Scenario:
//   - A 240-basis-point log-return shock arrives between ordinary observations.
//   - The analyst needs to see the shock enter and eventually leave the hourly window.
//   - PositiveExcess is a diagnostic; it is neither a jump test nor an order trigger.
//
// Process:
//   - Measure all three hours, preserving the exact original coordinates.
//   - Read windows immediately before, at, before exit and after exit of the shock.
//   - Report the fraction of variance not covered by uncorrected bipower variation.
func ExampleCompute_jump() {
	rows := exampleGrid([]float64{
		4, -3, 7, -5, 2, -4, 5, -6, 3, 2, -3, 4,
		240, -2, 4, -6, 3, -5, 7, -2, 4, -3, 5, -4,
		3, -7, 5, -4, 2, -5, 4, -3, 6, -2, 5, -4,
	})
	result, err := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns})
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	const shockIndex = 12
	for _, index := range []int{shockIndex - 1, shockIndex, shockIndex + hourReturns - 1, shockIndex + hourReturns} {
		point, err := result.At(index)
		if err != nil || point.Status != rv.Ready {
			fmt.Println("unexpected point:", index, err)
			return
		}
		// The ratio is an illustrative consumer calculation, not a new RV statistic.
		share := 0.0
		if point.Variance > 0 {
			share = point.PositiveExcess / point.Variance
		}
		fmt.Printf("minute=%d vol=%.2f bp excess_share=%.3f\n", point.EndNS/int64(time.Minute), point.Volatility*basisPointsPerFraction, share)
	}
	// Output:
	// minute=60 vol=14.76 bp excess_share=0.000
	// minute=65 vol=240.42 bp excess_share=0.969
	// minute=120 vol=240.44 bp excess_share=0.982
	// minute=125 vol=14.76 bp excess_share=0.000
}

// ExampleCompute_oscillation contrasts persistent alternating moves with a
// discontinuous shock for an engineered market-making risk review.
//
// Scenario:
//   - The first hour alternates around the same price in a stressed quote regime.
//   - The following hour has one large isolated move and otherwise small returns.
//   - A dashboard must retain B>A instead of silently forcing B down to A.
//
// Process:
//   - Measure complete windows at both hour boundaries using a single Compute call.
//   - Compare the variation, bipower and positive excess in squared-fraction units.
//   - Use the explicit policy externally; do not infer the probability of a jump.
func ExampleCompute_oscillation() {
	rows := exampleGrid([]float64{
		35, -35, 34, -36, 35, -35, 36, -34, 35, -35, 35, -35,
		2, -3, 1, -2, 3, 121, -2, 2, -1, 3, -2, 1,
	})
	ctx := context.Background()
	opts := rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns}
	// Reuse the same admitted batch: querying two coordinates must not trigger
	// two complete grid scans or two sets of exact arithmetic.
	result, err := rv.Compute(ctx, rows, opts)
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	alternating, err := result.At(hourReturns - 1)
	if err != nil {
		fmt.Println("first hour:", err)
		return
	}
	isolated, err := result.Last()
	if err != nil {
		fmt.Println("second hour:", err)
		return
	}
	fmt.Printf("alternating RV=%.8f BPV=%.8f excess=%.8f B>A=%t\n", alternating.Variance, alternating.Bipower, alternating.PositiveExcess, alternating.Bipower > alternating.Variance)
	fmt.Printf("isolated    RV=%.8f BPV=%.8f excess=%.8f B>A=%t\n", isolated.Variance, isolated.Bipower, isolated.PositiveExcess, isolated.Bipower > isolated.Variance)
	// Output:
	// alternating RV=0.00014704 BPV=0.00021163 excess=0.00000000 B>A=true
	// isolated    RV=0.00014691 BPV=0.00001004 excess=0.00013687 B>A=false
}

// ExampleCompute_session demonstrates a UTC risk-book cutover on a continuously
// observed synthetic digital-asset market. Reset is a policy boundary, not a gap fill.
//
// Scenario:
//   - The desk changes its session ledger at an explicit scheduled boundary.
//   - A valid first return after the boundary must start a new history.
//   - The dashboard withholds hourly evidence until all twelve new returns arrive.
//
// Process:
//   - Keep the grid regular; mark the first new-session row Reset=true.
//   - Inspect both sides of the boundary and the first newly ready row.
//   - Distinguish an observed zero from insufficient history using Status.
func ExampleCompute_session() {
	rows := exampleGrid([]float64{
		8, -6, 7, -5, 6, -4, 3, -2, 5, -3, 4, -2, 7, -6, 8, -4, 5, -3,
		0, 12, -10, 8, -6, 9, -7, 5, -4, 6, -5, 3, -2, 5, -3, 4, -2, 1,
	})
	const cutover = 18
	rows[cutover].Reset = true
	result, err := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns})
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	for _, index := range []int{cutover - 1, cutover, cutover + hourReturns - 2, cutover + hourReturns - 1, len(rows) - 1} {
		point, err := result.At(index)
		if err != nil {
			fmt.Println("point:", err)
			return
		}
		fmt.Printf("row=%d count=%d ready=%t vol=%.2f bp\n", index, point.Count, point.Status == rv.Ready, point.Volatility*basisPointsPerFraction)
	}
	// Output:
	// row=17 count=12 ready=true vol=16.31 bp
	// row=18 count=1 ready=false vol=0.00 bp
	// row=28 count=11 ready=false vol=0.00 bp
	// row=29 count=12 ready=true vol=24.19 bp
	// row=35 count=12 ready=true vol=14.80 bp
}

// ExampleCompute_matured demonstrates leakage-safe evaluation of a persistence
// forecast for the next-hour variation on an engineered five-hour return grid.
//
// Scenario:
//   - A price-source outage removes two adjacent return intervals.
//   - A forecast issued at t uses only the twelve returns ending at t.
//   - Its target is the disjoint twelve-return window ending at t+60 minutes.
//   - The evaluation cutoff arrives before the final supplied diagnostic suffix.
//
// Process:
//   - Admit missing returns with Valid=false and deliberately unusable payloads.
//   - Freeze a simple past-variance forecast, then separately join matured targets.
//   - Report the full scheduling denominator and the intersection used for MAE.
//
// AI-Hints: a ready future point is not an available label until its close has arrived.
func ExampleCompute_matured() {
	rows := exampleGrid([]float64{
		5, -6, 4, -3, 7, -5, 3, -2, 6, -4, 5, -3,
		8, -7, 9, -6, 8, -5, 7, -4, 5, -3, 6, -5,
		10, -12, 11, -8, 9, -7, 6, -5, 7, -6, 5, -4,
		15, -14, 12, -10, 11, -9, 8, -7, 10, -8, 6, -5,
		8, -6, 7, -5, 4, -3, 6, -4, 5, -3, 4, -2,
	})
	// One unavailable close invalidates the return ending there and the next one.
	const firstMissingReturn = 25
	for _, i := range []int{firstMissingReturn, firstMissingReturn + 1} {
		rows[i].Valid = false
		rows[i].LogReturn = math.NaN()
	}
	// Restrict admission itself to prices available by the evaluation cutoff.
	const cutoffIndex = 55
	result, err := rv.Compute(context.Background(), rows[:cutoffIndex+1], rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns})
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	// Freeze persistence forecasts and their own readiness before looking up targets.
	// This replay assumes each admitted source observation was available at its close.
	forecasts := make([]float64, len(result.Points))
	forecastValid := make([]bool, len(result.Points))
	features, matured, paired := 0, 0, 0
	for i, feature := range result.Points {
		if feature.Status == rv.Ready {
			forecasts[i], forecastValid[i] = feature.Variance, true
			features++
		}
	}
	absoluteLoss := 0.0
	for i := range forecasts {
		// Maturity is an independent availability gate, not a numeric comparison.
		targetIndex := i + hourReturns
		if targetIndex > cutoffIndex || result.Points[targetIndex].Status != rv.Ready {
			continue
		}
		matured++
		if !forecastValid[i] {
			continue
		}
		paired++
		absoluteLoss += math.Abs(result.Points[targetIndex].Variance - forecasts[i])
	}
	fmt.Printf("cutoff=%d scheduled=%d feature_ready=%d matured=%d paired=%d\n", cutoffIndex, cutoffIndex+1, features, matured, paired)
	if paired == 0 {
		fmt.Println("MAE undefined: insufficient common history")
		return
	}
	fmt.Printf("persistence_mae=%.9f paired_fraction=%.3f\n", absoluteLoss/float64(paired), float64(paired)/float64(cutoffIndex+1))
	// Output:
	// cutoff=55 scheduled=56 feature_ready=32 matured=31 paired=8
	// persistence_mae=0.000003744 paired_fraction=0.143
}

// ExampleComputeLast_recoveryGate demonstrates a stale-data guard in a pricing
// risk dashboard built from synthetic USD-denominated commodity closing quotes.
//
// Scenario:
//   - A reconciliation desk has three hours of scheduled five-minute closes.
//   - One close is missing; the return into that close and the next return are unknown.
//   - After the outage, the desk requires twelve new observed returns before
//     displaying the trailing-hour risk figure. This is a data-quality gate,
//     not a recommendation to change an exposure or trade.
//
// Process:
//   - Convert adjacent available positive closes to natural-log fractions.
//   - At three successive cutoffs, admit only returns whose closes have arrived.
//   - Use ComputeLast for a one-coordinate snapshot; do not search backward for
//     an earlier Ready result. Use ComputeAt once to audit the outage boundary.
//
// AI-Hints:
//   - Production adapters should use series.Validate and series.LogReturns on
//     contiguous admitted price runs, preserving the original scheduled grid.
//   - The static fixture has immediate close availability; delayed prices require
//     a separate availability gate before publishing any risk snapshot.
func ExampleComputeLast_recoveryGate() {
	// Engineered, positive prices; zero is a missing-payload marker only because
	// the independent presence mask below explicitly excludes that source slot.
	prices := []float64{
		82.10, 82.13, 82.08, 82.12, 82.15, 82.09, 82.11, 82.16, 82.14, 82.18,
		82.15, 82.20, 82.17, 82.23, 82.19, 82.22, 82.18, 82.21, 0,
		82.50, 82.54, 82.51, 82.55, 82.57, 82.52, 82.56, 82.60, 82.58,
		82.62, 82.59, 82.63, 82.65, 82.61, 82.64, 82.67, 82.66, 82.70,
	}
	const missingClose = 18
	rows := make([]rv.Observation, len(prices)-1)
	for i := range rows {
		// The return ending at price index i+1 uses exactly two adjacent closes.
		row := rv.Observation{EndNS: int64(i+1) * fiveMinuteNS}
		row.Valid = i != missingClose && i+1 != missingClose
		if row.Valid {
			// These nearby positive prices have a safe relative change. No return
			// is calculated from or across the missing price.
			row.LogReturn = math.Log1p((prices[i+1] - prices[i]) / prices[i])
		}
		rows[i] = row
	}
	ctx := context.Background()
	opts := rv.Options{CadenceNS: fiveMinuteNS, Window: hourReturns}
	for _, cutoff := range []int{missingClose + 1, missingClose + hourReturns, missingClose + hourReturns + 1} {
		// cutoff is a price index; rows[:cutoff] contains only closed intervals.
		point, err := rv.ComputeLast(ctx, rows[:cutoff], opts)
		if err != nil {
			fmt.Println("snapshot:", err)
			return
		}
		if point.Status != rv.Ready {
			fmt.Printf("minute=%d count=%d dashboard=withheld\n", point.EndNS/int64(time.Minute), point.Count)
			continue
		}
		fmt.Printf("minute=%d count=%d dashboard=ready vol=%.2f bp\n", point.EndNS/int64(time.Minute), point.Count, point.Volatility*basisPointsPerFraction)
	}
	// A historical lookup retains the gap itself; it is not a zero observation.
	gap, err := rv.ComputeAt(ctx, rows, opts, missingClose-1)
	if err != nil {
		fmt.Println("audit:", err)
		return
	}
	fmt.Printf("outage_row=%d gap=%t\n", missingClose-1, gap.Status == rv.Gap)
	// Output:
	// minute=95 count=0 dashboard=withheld
	// minute=150 count=11 dashboard=withheld
	// minute=155 count=12 dashboard=ready vol=14.88 bp
	// outage_row=17 gap=true
}
