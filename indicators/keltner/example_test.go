// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner_test demonstrates causal volatility-channel workflows.
// Examples distinguish published market history from engineered stress fixtures;
// all computations use fixed offline inputs and retain original bar alignment.
package keltner_test

import (
	"context"
	"fmt"
	"slices"

	"github.com/lvlath/go/indicators/bbands"
	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
)

// ExampleCompute_trendAcceleration demonstrates a physical-energy procurement
// desk monitoring an abrupt upward repricing of a USD/barrel feed.
//
// Scenario:
//   - The desk has a daily approved close, high and low for each closed session.
//   - The prior-channel upper band is an as-of reference available before today's close.
//   - A close outside that reference with a rising current centerline warrants
//     an analyst's price-risk review, not an automatic trade or procurement order.
//
// Options:
//   - MeanPeriod=10 tracks the trend; ATRPeriod=7 reacts to shorter range dynamics.
//   - SeedSMA makes the initial centerline depend on a complete prefix; k=2.
//
// Process:
//   - Admit an engineered 24-session stress replay with a genuine interbar gap.
//   - Calculate the canonical channels, then compare only adjacent valid rows.
//   - Report the first upside crossing, the prior available threshold, today's
//     current-inclusive upper band and the change in baseline.
//
// Use case: risk-desk exception review and comparison of pre-bar references with
// post-close feature values. The fixture is synthetic, not a historical oil quote.
// Complexity: O(n) time and O(n) memory, including all three input channels.
// AI-Hints: do not treat today's upper band as known before today's bar closes;
// prior-threshold crossing and current-inclusive excursion are different observations.
func ExampleCompute_trendAcceleration() {
	// Each row is {high, low, close} in USD/barrel, ordered by completed session.
	bars := [][3]float64{
		{72.10, 71.35, 71.80}, {72.35, 71.55, 72.05}, {72.40, 71.60, 71.95},
		{72.05, 71.25, 71.55}, {72.00, 71.20, 71.75}, {72.45, 71.60, 72.20},
		{72.55, 71.85, 72.10}, {72.30, 71.55, 71.95}, {72.55, 71.75, 72.35},
		{72.70, 72.05, 72.25}, {72.65, 71.95, 72.10}, {72.80, 72.00, 72.45},
		{72.95, 72.30, 72.65}, {73.00, 72.35, 72.55}, {72.85, 72.15, 72.50},
		{73.10, 72.45, 72.95}, {73.20, 72.60, 72.85}, {73.25, 72.75, 73.05},
		{73.35, 72.75, 73.10}, {78.10, 76.25, 77.80}, {79.20, 77.00, 78.85},
		{79.35, 77.90, 78.20}, {78.70, 77.40, 77.95}, {79.00, 78.00, 78.60},
	}
	// Preserve the original chronology; converting row layout does not sort or fill bars.
	high, low, closes := make([]float64, len(bars)), make([]float64, len(bars)), make([]float64, len(bars))
	for i, row := range bars {
		high[i], low[i], closes[i] = row[0], row[1], row[2]
	}
	const meanPeriod, atrPeriod, multiplier = 10, 7, 2.0
	channel, err := keltner.Compute(context.Background(), high, low, closes, keltner.Options{
		MeanPeriod: meanPeriod, ATRPeriod: atrPeriod, Multiplier: multiplier, Seed: ema.SeedSMA,
	})
	if err != nil { // Never consume a failed or partially computed channel.
		fmt.Println("channel error:", err)
		return
	}
	// A crossing compares the previous and current closes with their respective
	// prior available thresholds. Require three ready rows for both comparisons.
	for i := 2; i < len(closes); i++ {
		if !channel.Valid[i-2] || !channel.Valid[i-1] || !channel.Valid[i] {
			continue // Unknown readiness is not a prior in-band observation.
		}
		previousOutside := closes[i-1] > channel.Upper[i-2]
		currentOutside := closes[i] > channel.Upper[i-1]
		if previousOutside || !currentOutside || channel.Middle[i] <= channel.Middle[i-1] {
			continue // Require a new upside crossing with post-close centerline acceleration.
		}
		fmt.Printf("session=%02d close=%.2f prior-upper=%.2f\n", i+1, closes[i], channel.Upper[i-1])
		fmt.Printf("current-upper=%.2f center-change=%.2f post-close-excursion=%t\n",
			channel.Upper[i], channel.Middle[i]-channel.Middle[i-1], closes[i] > channel.Upper[i])
		fmt.Println("review=energy-price-risk")
		break // Report the first observed event, not the largest event selected with hindsight.
	}

	// Output:
	// session=20 close=77.80 prior-upper=74.01
	// current-upper=76.18 center-change=0.93 post-close-excursion=true
	// review=energy-price-risk
}

// ExampleCompute_volatilityExpansion compares short and long volatility horizons
// on published daily Bitcoin/USD observations rather than a flat invented series.
//
// Scenario:
//   - A digital-asset collateral service compares two channels across a changing
//     price environment; it needs interpretable widths in USD, not trading signals.
//   - The 10/10/1.5 fast channel and 20/20/2 slow channel have different scales.
//     Compare each with its own earlier width, not the raw widths to each other.
//
// Data:
//   - BTC-USD daily historical High, Low, Close, 2025-10-14 through 2025-11-12.
//   - Sources: https://ca.finance.yahoo.com/quote/BTC-USD/history/ and
//     https://sg.finance.yahoo.com/quote/BTC-USD/history/
//   - Fixed historical rows at the source's displayed two-decimal precision,
//     transcribed in ascending date order; no live request or revised-price feed.
//
// Process:
//   - Compute both SMA-seeded channels and require their common readiness.
//   - Compare 2025-11-02, 2025-11-07 and 2025-11-12; print expansion and cooling.
//   - Treat the percentage as change in displayed full-band width, not exact ATR
//     recovery or a position-size instruction.
//
// Complexity: O(n) time and space for two independent batch calculations.
// AI-Hints: keep both horizons, multipliers, units and seed modes explicit.
func ExampleCompute_volatilityExpansion() {
	// Rows are {high, low, close}; dates are consecutive daily observations.
	bars := [][3]float64{
		{115502.88, 110029.48, 113118.66}, // 2025-10-14
		{113622.38, 110235.84, 110783.16},
		{111990.81, 107537.03, 108186.04},
		{109235.80, 103598.43, 106467.79},
		{107490.98, 106387.45, 107198.27},
		{109488.99, 106157.79, 108666.71}, // 2025-10-19
		{111711.03, 107485.02, 110588.93},
		{113996.34, 107534.75, 108476.89},
		{109115.13, 106778.00, 107688.59},
		{111288.59, 107548.43, 110069.73},
		{111842.53, 109770.15, 111033.92},
		{111947.70, 110704.41, 111641.73},
		{115260.91, 111268.48, 114472.45},
		{116273.31, 113882.29, 114119.33},
		{116078.98, 112291.68, 112956.16},
		{113642.73, 109368.72, 110055.30},
		{111612.35, 106376.69, 108305.55},
		{111031.82, 108288.27, 109556.16}, // 2025-10-31
		{110574.90, 109372.95, 110064.02}, // 2025-11-01
		{111167.31, 109523.45, 110639.63},
		{110764.91, 105336.36, 106547.52},
		{107264.88, 98962.06, 101590.52},
		{104534.70, 98989.91, 103891.84},
		{104147.30, 100336.87, 101301.29},
		{104052.91, 99257.05, 103372.41}, // 2025-11-07
		{103373.56, 101458.04, 102282.12},
		{105418.37, 101468.88, 104719.64},
		{106564.70, 104350.65, 105996.59},
		{107428.26, 102457.33, 102997.47},
		{105297.23, 100836.62, 101663.19}, // 2025-11-12
	}
	high, low, closes := make([]float64, len(bars)), make([]float64, len(bars)), make([]float64, len(bars))
	for i, row := range bars {
		high[i], low[i], closes[i] = row[0], row[1], row[2]
	}
	ctx := context.Background()
	fast, err := keltner.ComputeSMA(ctx, high, low, closes, 10, 10, 1.5)
	if err != nil {
		fmt.Println("fast channel error:", err)
		return
	}
	slow, err := keltner.ComputeSMA(ctx, high, low, closes, 20, 20, 2)
	if err != nil {
		fmt.Println("slow channel error:", err)
		return
	}
	const reference, shock = 19, 24 // 2025-11-02 and 2025-11-07, respectively.
	last := len(closes) - 1
	if !fast.Valid[reference] || !slow.Valid[reference] || !fast.Valid[shock] || !slow.Valid[shock] || !fast.Valid[last] || !slow.Valid[last] {
		fmt.Println("comparison unavailable")
		return
	}
	fmt.Printf("BTC-USD 2025-11-02 / 2025-11-07 / 2025-11-12 close=%.2f USD\n", closes[last])
	for _, item := range []struct {
		name   string
		result *keltner.Result
	}{{"fast 10/10/1.5", fast}, {"slow 20/20/2", slow}} {
		// These ordinary market-scale displayed bands have finite, positive widths.
		before := item.result.Upper[reference] - item.result.Lower[reference]
		during := item.result.Upper[shock] - item.result.Lower[shock]
		after := item.result.Upper[last] - item.result.Lower[last]
		if before <= 0 || during <= 0 { // No percentage change relative to an undefined zero denominator.
			fmt.Printf("%s relative-width-change unavailable\n", item.name)
			continue
		}
		fmt.Printf("%s width=%.2f -> %.2f -> %.2f USD\n", item.name, before, during, after)
		fmt.Printf("  expansion=%+.2f%% cooling=%+.2f%%\n", 100*(during/before-1), 100*(after/during-1))
	}

	// Output:
	// BTC-USD 2025-11-02 / 2025-11-07 / 2025-11-12 close=101663.19 USD
	// fast 10/10/1.5 width=9696.97 -> 12425.25 -> 11796.12 USD
	//   expansion=+28.14% cooling=-5.06%
	// slow 20/20/2 width=13747.23 -> 15629.38 -> 15319.23 USD
	//   expansion=+13.69% cooling=-1.98%
}

// ExampleCompute_squeezeComposition demonstrates a caller-side consolidation
// state audit by joining Bollinger and Keltner channels on the same closed bar.
//
// Scenario:
//   - A market-data quality service distinguishes contained rolling close
//     dispersion from the ATR envelope, then records the first release event.
//   - A controlled quiet-to-shock replay has nonconstant closes, distinct
//     intrabar extremes and an abrupt repricing. The engineered data makes the
//     known/unknown and release states reproducible, without a profitability claim.
//
// Options:
//   - Keltner uses its named 20/10/2/SMA preset; BBands uses P=20, DDOF=0, k=2.
//
// Process:
//   - Compute independent public results; intersect both masks per index.
//   - Strict containment excludes equality. Unknown bars reset adjacency.
//   - Report transitions, including release only between adjacent known states.
//
// Complexity: Keltner O(n); BBands additionally performs its documented
// exact-window reductions, O(n*P) for variable P; caller join is O(n), O(1) scratch.
// AI-Hints: do not move this strategy-layer state machine into keltner.Result.
func ExampleCompute_squeezeComposition() {
	// A synthetic 36-bar index-futures replay, in price points, with a late shock.
	closes := []float64{
		4800.25, 4800.75, 4799.75, 4801.00, 4800.25, 4799.50,
		4800.50, 4801.25, 4800.00, 4799.75, 4800.25, 4800.75,
		4799.50, 4800.00, 4801.00, 4800.50, 4799.75, 4800.25,
		4801.25, 4800.00, 4799.50, 4800.75, 4801.00, 4799.75,
		4800.50, 4801.25, 4799.50, 4800.25, 4800.75, 4801.00,
		4836.00, 4841.25, 4834.75, 4838.00, 4830.50, 4828.75,
	}
	high, low := make([]float64, len(closes)), make([]float64, len(closes))
	for i, price := range closes {
		// Vary both intrabar sides; the gap at the shock remains in the ATR history.
		high[i] = price + 1.75 + float64(i%3)*0.25
		low[i] = price - 1.25 - float64(i%4)*0.25
	}
	ctx := context.Background()
	kc, err := keltner.ComputeClassic(ctx, high, low, closes)
	if err != nil {
		fmt.Println("Keltner error:", err)
		return
	}
	bb, err := bbands.Compute(ctx, closes, bbands.Options{Period: 20, DDOF: 0, Multiplier: 2})
	if err != nil {
		fmt.Println("BBands error:", err)
		return
	}
	previousKnown, previousInside := false, false
	unknown := 0
	for i := range closes {
		if !kc.Valid[i] || !bb.Valid[i] {
			unknown++
			previousKnown, previousInside = false, false // Break event adjacency across unknown rows.
			continue
		}
		inside := bb.Lower[i] > kc.Lower[i] && bb.Upper[i] < kc.Upper[i]
		release := previousKnown && previousInside && !inside // Strict true-to-false transition.
		if !previousKnown || inside != previousInside {
			fmt.Printf("bar=%02d contained=%t release=%t BB=[%.2f,%.2f] KC=[%.2f,%.2f]\n",
				i+1, inside, release, bb.Lower[i], bb.Upper[i], kc.Lower[i], kc.Upper[i])
		}
		previousKnown, previousInside = true, inside
	}
	fmt.Printf("warmup-unknown=%d\n", unknown)

	// Output:
	// bar=20 contained=true release=false BB=[4799.24,4801.38] KC=[4793.05,4807.58]
	// bar=31 contained=false release=true BB=[4786.59,4817.73] KC=[4789.94,4817.66]
	// warmup-unknown=19
}

// ExampleCompute_signedSpread models a signed calendar-spread risk feed that
// moves from a quoted plateau to a less negative spread with intrabar range.
//
// Scenario: a negative near-minus-far spread is meaningful. A zero-width ready
// channel is an observed stable feature, not evidence of missing observations.
// SeedFirst supplies an immediate EMA internally, but ATR still requires four bars.
// The caller reports the first ready plateau, the later range change and masks.
//
// Complexity: O(n) time and space; monitoring reads O(1) per chosen row.
// AI-Hints: do not clamp signed prices, divide by a nonpositive center, or replace
// a masked early center with the unmasked EMA value.
func ExampleCompute_signedSpread() {
	// Engineered settlement spread bars in USD/barrel; zero-width plateaus are intentional.
	closes := []float64{-2.50, -2.50, -2.50, -2.50, -2.50, -2.50, -2.50, -2.50, -2.25, -1.75, -1.25, -0.75, -0.25, 0.25, 0.50, 0.25}
	high, low := slices.Clone(closes), slices.Clone(closes)
	for i := 8; i < len(closes); i++ {
		high[i], low[i] = closes[i]+0.25, closes[i]-0.25 // Introduce real range only after the plateau.
	}
	r, err := keltner.ComputeFirst(context.Background(), high, low, closes, 6, 4, 2)
	if err != nil {
		fmt.Println("spread error:", err)
		return
	}
	for _, i := range []int{2, 3, 7, 11, 15} {
		if !r.Valid[i] {
			fmt.Printf("bar=%02d feature=unknown\n", i+1)
			continue // Do not print masked zero as a settlement observation.
		}
		fmt.Printf("bar=%02d close=%+.2f lower=%+.2f middle=%+.2f upper=%+.2f\n",
			i+1, closes[i], r.Lower[i], r.Middle[i], r.Upper[i])
	}

	// Output:
	// bar=03 feature=unknown
	// bar=04 close=-2.50 lower=-2.50 middle=-2.50 upper=-2.50
	// bar=08 close=-2.50 lower=-2.50 middle=-2.50 upper=-2.50
	// bar=12 close=-0.75 lower=-2.58 middle=-1.61 upper=-0.64
	// bar=16 close=+0.25 lower=-1.35 middle=-0.24 upper=+0.88
}

// ExampleCompute_insufficientHistory demonstrates a restart and correction replay
// for a feature store that requires complete, versioned closed-bar inputs.
//
// Scenario:
//   - A recovering service initially has only twelve of twenty required bars.
//   - The successful all-masked result must not be serialized as a zero-price feature.
//   - After the archive is restored, replay the original chronological history.
//   - A subsequent source correction requires explicit recomputation; old caller-
//     owned outputs remain unchanged and earlier unaffected rows remain causal.
//
// Process: use the named 20/10/2 preset, compare readiness and audit the corrected
// row and the final row. The deterministic equity-like fixture is synthetic.
// Complexity: each replay O(n) time/space, with retained artifacts owned by caller.
// AI-Hints: this is not a Stream or snapshot API; do not fill missing warmup rows.
func ExampleCompute_insufficientHistory() {
	closes := []float64{101.25, 102.10, 101.80, 103.15, 102.90, 104.20, 103.65, 104.55, 105.10, 104.85, 106.00, 105.50,
		106.25, 106.90, 105.85, 106.45, 107.10, 107.85, 108.10, 107.60, 108.45, 109.10, 109.60, 110.25, 109.75, 110.40}
	high, low := make([]float64, len(closes)), make([]float64, len(closes))
	for i, price := range closes {
		high[i], low[i] = price+0.40+float64(i%3)*0.10, price-0.35-float64(i%2)*0.15
	}
	ctx := context.Background()
	const restoredPrefix = 12
	startup, err := keltner.ComputeClassic(ctx, high[:restoredPrefix], low[:restoredPrefix], closes[:restoredPrefix])
	if err != nil {
		fmt.Println("startup error:", err)
		return
	}
	ready := 0
	for _, valid := range startup.Valid {
		if valid {
			ready++
		}
	}
	fmt.Printf("restart bars=%d ready=%d nil=%t\n", len(startup.Valid), ready, startup.IsNil())
	full, err := keltner.ComputeClassic(ctx, high, low, closes)
	if err != nil {
		fmt.Println("restored history error:", err)
		return
	}
	const previous, correctedIndex = 19, 20
	if !full.Valid[previous] || !full.Valid[correctedIndex] {
		fmt.Println("archive remains unavailable")
		return
	}
	// Simulate a correction of one source close while preserving its H/L envelope.
	// Own the revised series separately; neither the old input nor result is overwritten.
	revised := slices.Clone(closes)
	revised[correctedIndex] += 0.25
	updated, err := keltner.ComputeClassic(ctx, high, low, revised)
	if err != nil {
		fmt.Println("correction error:", err)
		return
	}
	last := len(closes) - 1
	if !updated.Valid[last] || !full.Valid[last] {
		fmt.Println("corrected feature unavailable")
		return
	}
	fmt.Printf("restored bars=%d first-ready=%t at bar=%d\n", len(full.Valid), full.Valid[previous], previous+1)
	fmt.Printf("pre-correction row unchanged=%t\n", full.Middle[previous] == updated.Middle[previous] && full.Upper[previous] == updated.Upper[previous] && full.Lower[previous] == updated.Lower[previous])
	fmt.Printf("corrected close=%.2f -> %.2f last-center=%.5f -> %.5f\n", closes[correctedIndex], revised[correctedIndex], full.Middle[last], updated.Middle[last])

	// Output:
	// restart bars=12 ready=0 nil=false
	// restored bars=26 first-ready=true at bar=20
	// pre-correction row unchanged=true
	// corrected close=108.45 -> 108.70 last-center=107.14975 -> 107.16419
}
