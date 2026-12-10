// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape_test demonstrates end-to-end consumption of closed-bar morphology.
// This file uses deterministic engineered market replays, not claimed historical executions.
// AI-Hints: geometric candidates are not trades or forecasts; availability and labels belong to the caller.

package candleshape_test

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/market/candleshape"
)

// ExampleDescribe demonstrates a live close-event morphology gate for a BTC/USDT surveillance desk.
// The desk queues long-lower-shadow bars for human review after a sharp intrabar excursion;
// a separate process owns trend context, spread, volume and any subsequent confirmation.
//
// Scenario:
//   - Twelve engineered one-minute spot OHLC observations in USDT, finalized in input order.
//   - A caller-registered gate requires Lower >= 0.60 and Body <= 0.25 on a measurable bar.
//   - Bullish, bearish and unchanged closes are reported separately, not inferred from body size.
//
// Process:
//   - Admit one completed bar at a time through Describe; reject corrupt values before classification.
//   - Apply the same rule at the close event, never using the next observation for selection.
//   - Publish original slot and the three feature values for review and reproducibility.
//
// Complexity:
//   - O(1) per close event; O(n) for the replay with no feature-history buffer.
//
// AI-Hints:
//   - A long lower shadow cannot prove institutional activity or a future reversal.
func ExampleDescribe() {
	const minLower, maxBody = 0.60, 0.25 // Registered morphology policy, not package defaults.
	bars := []candleshape.Bar{
		{Open: 67120, High: 67200, Low: 66500, Close: 67160}, // Sharp lower excursion, recovered close.
		{Open: 67160, High: 67400, Low: 67000, Close: 67380}, // Expansion, not a rejection.
		{Open: 67380, High: 67400, Low: 67200, Close: 67340}, // Bearish narrow body above the low.
		{Open: 67340, High: 67410, Low: 67280, Close: 67300},
		{Open: 67300, High: 67340, Low: 66800, Close: 67280}, // Bearish close can still meet the gate.
		{Open: 67280, High: 67500, Low: 67220, Close: 67480},
		{Open: 67480, High: 67480, Low: 67480, Close: 67480}, // Flat, admitted but not measurable.
		{Open: 67480, High: 67500, Low: 67000, Close: 67480}, // Measurable doji, not a flat candle.
		{Open: 67480, High: 67600, Low: 67420, Close: 67580},
		{Open: 67580, High: 67620, Low: 67200, Close: 67320},
		{Open: 67320, High: 67400, Low: 66900, Close: 67350},
		{Open: 67350, High: 67580, Low: 67300, Close: 67500},
	}
	measurable, candidates := 0, 0
	for i, b := range bars {
		// This is the information set available when the current minute closes.
		s, err := candleshape.Describe(b)
		if err != nil {
			fmt.Printf("reject slot=%d: %v\n", i, err)
			return
		}
		if !s.Defined {
			continue // An admitted flat price is not a morphological observation.
		}
		measurable++
		if s.Lower < minLower || s.Body > maxBody {
			continue // Expansion and insufficient lower rejection stay outside the review cohort.
		}
		candidates++
		fmt.Printf("review slot=%02d body=%.3f upper=%.3f lower=%.3f direction=%+d\n", i, s.Body, s.Upper, s.Lower, s.Direction)
	}
	fmt.Printf("closed=%d measurable=%d review=%d\n", len(bars), measurable, candidates)
	// Output:
	// review slot=00 body=0.057 upper=0.057 lower=0.886 direction=+1
	// review slot=02 body=0.200 upper=0.100 lower=0.700 direction=-1
	// review slot=04 body=0.037 upper=0.074 lower=0.889 direction=-1
	// review slot=07 body=0.000 upper=0.040 lower=0.960 direction=+0
	// review slot=10 body=0.060 upper=0.100 lower=0.840 direction=+1
	// closed=12 measurable=11 review=5
}

// ExampleSeries_marketFeedGaps demonstrates batch quality control after a market-data reconnect.
// A twelve-slot ETH/USDT replay preserves the exchange calendar supplied by the application.
//
// Scenario:
//   - Two scheduled minutes have no verified observation; their payloads are deliberately corrupt.
//   - One observed minute is flat. Another present row initially has impossible OHLC geometry.
//   - The ingestion service later supplies the corrected row; the example never auto-masks an error.
//
// Process:
//   - Reject the initial batch atomically and classify ErrOHLC with errors.Is.
//   - Replay after a caller-owned source correction, retaining every original index.
//   - Report coverage and gap/flat indices for downstream feature-label joins.
//
// Complexity:
//   - O(n) time and O(n) output for each call, O(1) kernel workspace.
//
// AI-Hints:
//   - Do not delete masked slots or treat a rejected batch as a partially usable prefix.
func ExampleSeries_marketFeedGaps() {
	bars := []candleshape.Bar{
		{Open: 3520, High: 3528, Low: 3514, Close: 3526},
		{Open: 3526, High: 3530, Low: 3520, Close: 3524},
		{Open: math.NaN(), High: math.Inf(1)}, // Upstream reconnect placeholder, not a price.
		{Open: 3524, High: 3524, Low: 3524, Close: 3524},
		{Open: 3524, High: 3534, Low: 3510, Close: 3530},
		{Open: 3530, High: 3535, Low: 3527, Close: 3534},
		{Open: 3534, High: 3532, Low: 3520, Close: 3531}, // Present but physically impossible.
		{Open: 3531, High: 3540, Low: 3524, Close: 3538},
		{High: -1, Low: 1}, // Another unavailable minute with inverted bounds.
		{Open: 3538, High: 3542, Low: 3530, Close: 3534},
		{Open: 3534, High: 3537, Low: 3520, Close: 3525},
		{Open: 3525, High: 3540, Low: 3524, Close: 3536},
	}
	valid := []bool{true, true, false, true, true, true, true, true, false, true, true, true}
	ctx := context.Background()
	first, err := candleshape.Series(ctx, bars, valid)
	fmt.Printf("initial rejected=%t no-partial=%t\n", errors.Is(err, candleshape.ErrOHLC), first == nil)
	// Do not repair prices inside the feature kernel. This is an explicitly revised source record.
	bars[6] = candleshape.Bar{Open: 3534, High: 3536, Low: 3520, Close: 3531}
	shapes, err := candleshape.Series(ctx, bars, valid)
	if err != nil {
		fmt.Println(err)
		return
	}
	missing, flat, defined := 0, 0, 0
	for i, s := range shapes {
		switch {
		case !s.Valid:
			missing++
			fmt.Printf("slot=%02d missing\n", i)
		case !s.Defined:
			flat++
			fmt.Printf("slot=%02d flat\n", i)
		default:
			defined++
		}
	}
	fmt.Printf("slots=%d present=%d missing=%d flat=%d measurable=%d\n", len(shapes), len(shapes)-missing, missing, flat, defined)
	fmt.Printf("present-coverage=%.2f%% morphology-coverage=%.2f%%\n", 100*float64(len(shapes)-missing)/float64(len(shapes)), 100*float64(defined)/float64(len(shapes)))
	// Output:
	// initial rejected=true no-partial=true
	// slot=02 missing
	// slot=03 flat
	// slot=08 missing
	// slots=12 present=10 missing=2 flat=1 measurable=9
	// present-coverage=83.33% morphology-coverage=75.00%
}

// ExampleSeries_instrumentUnits demonstrates cross-market morphology without price-level normalization.
// Four groups of engineered quotes contain lower-shadow rejection, directional expansion and doji regimes.
//
// Scenario:
//   - A feature service handles BTC spot, USD-M linear futures, coin-margined inverse quotes,
//     and signed calendar spreads. All four groups use the same dimensionless geometry.
//   - The inverse instrument's quote price is not inverted here; contract payoff is a different model.
//
// Process:
//   - Use one aligned batch per instrument, in its own quote units.
//   - Count candidate, expansion and unchanged-close states with explicit thresholds.
//   - Compare a representative shape across instruments without comparing absolute price or PnL.
//
// Complexity:
//   - O(n) per instrument, O(n) output, O(1) additional classification state.
//
// AI-Hints:
//   - Do not mix different instruments inside one bar or use morphology as a leverage/return conversion.
func ExampleSeries_instrumentUnits() {
	const lowerGate, bodyGate, expansionGate = 0.60, 0.25, 0.70
	feeds := []struct {
		name string
		bars []candleshape.Bar
	}{
		{"BTC spot", []candleshape.Bar{
			{Open: 67120, High: 67150, Low: 67000, Close: 67135},
			{Open: 67135, High: 67270, Low: 67120, Close: 67255},
			{Open: 67255, High: 67330, Low: 67180, Close: 67255},
		}},
		{"BTC USD-M", []candleshape.Bar{
			{Open: 67170, High: 67200, Low: 67050, Close: 67185},
			{Open: 67185, High: 67320, Low: 67170, Close: 67305},
			{Open: 67305, High: 67380, Low: 67230, Close: 67305},
		}},
		{"BTC inverse quote", []candleshape.Bar{
			{Open: 67140, High: 67170, Low: 67020, Close: 67155},
			{Open: 67155, High: 67290, Low: 67140, Close: 67275},
			{Open: 67275, High: 67350, Low: 67200, Close: 67275},
		}},
		{"signed calendar spread", []candleshape.Bar{
			{Open: -30, High: 0, Low: -150, Close: -15},
			{Open: -15, High: 120, Low: -30, Close: 105},
			{Open: 105, High: 180, Low: 30, Close: 105},
		}},
	}
	for _, feed := range feeds {
		shapes, err := candleshape.Series(context.Background(), feed.bars, nil)
		if err != nil {
			fmt.Printf("%s: %v\n", feed.name, err)
			return
		}
		candidates, expansions, unchanged := 0, 0, 0
		for _, s := range shapes {
			if !s.Defined {
				continue
			}
			if s.Lower >= lowerGate && s.Body <= bodyGate {
				candidates++
			}
			if s.Body >= expansionGate {
				expansions++
			}
			if s.Direction == candleshape.DirectionUnchanged {
				unchanged++
			}
		}
		fmt.Printf("%s: first=(%.2f,%.2f,%.2f) review=%d expansion=%d doji=%d\n", feed.name, shapes[0].Body, shapes[0].Upper, shapes[0].Lower, candidates, expansions, unchanged)
	}
	// Output:
	// BTC spot: first=(0.10,0.10,0.80) review=1 expansion=1 doji=1
	// BTC USD-M: first=(0.10,0.10,0.80) review=1 expansion=1 doji=1
	// BTC inverse quote: first=(0.10,0.10,0.80) review=1 expansion=1 doji=1
	// signed calendar spread: first=(0.10,0.10,0.80) review=1 expansion=1 doji=1
}

// ExampleSeries_cohort demonstrates a causal feature-to-label join and paired model audit.
// It deliberately separates candidate availability at close t from a one-bar label at close t+1.
//
// Scenario:
//   - Sixteen engineered futures-price slots include one feed gap and one verified flat bar.
//   - The experiment registers a lower-shadow rule before replay and compares two fixed predictions
//     of next-close change: a zero-change baseline and a hypothetical +2 price-unit predictor.
//   - Both predictions are scored on exactly the same matured candidate indices; missing labels
//     are not silently dropped from the candidate count or bridged across the feed gap.
//
// Process:
//   - Analyze publishes the complete nilable feature artifact. At reads the original slot.
//   - Select from current morphology only, then separately admit the next observation as a label.
//   - Report coverage, pending/unavailable labels and paired MAE, not profit or statistical proof.
//
// Complexity:
//   - O(n) time and O(n) feature output, O(1) additional evaluation state.
//
// AI-Hints:
//   - A later confirming bar would change KnownAt; do not attach its information to the current candidate.
func ExampleSeries_cohort() {
	const minLower, maxBody = 0.60, 0.25
	const baselineDelta, alternativeDelta = 0.0, 2.0 // Frozen illustrative predictions in price units.
	bars := []candleshape.Bar{
		{Open: 100, High: 103, Low: 90, Close: 102},
		{Open: 102, High: 106, Low: 101, Close: 105},
		{Open: 105, High: 106, Low: 95, Close: 104},
		{Open: math.NaN()}, // Label for the preceding candidate is unavailable.
		{Open: 100, High: 102, Low: 91, Close: 101},
		{Open: 101, High: 107, Low: 100, Close: 106},
		{Open: 107, High: 107, Low: 107, Close: 107},
		{Open: 107, High: 108, Low: 97, Close: 106},
		{Open: 106, High: 109, Low: 102, Close: 103},
		{Open: 103, High: 110, Low: 102, Close: 109},
		{Open: 109, High: 110, Low: 99, Close: 108},
		{Open: 108, High: 112, Low: 107, Close: 109},
		{Open: 109, High: 112, Low: 108, Close: 110},
		{Open: 110, High: 111, Low: 98, Close: 109},
		{Open: 109, High: 110, Low: 105, Close: 106},
		{Open: 106, High: 108, Low: 96, Close: 107}, // The next label has not matured.
	}
	valid := []bool{true, true, true, false, true, true, true, true, true, true, true, true, true, true, true, true}
	result, err := candleshape.Analyze(context.Background(), bars, valid)
	if err != nil {
		fmt.Println(err)
		return
	}
	eligible, candidates, matured, unavailable, pending := 0, 0, 0, 0, 0
	baselineLoss, alternativeLoss := 0.0, 0.0
	for i := 0; i < result.Len(); i++ {
		s, err := result.At(i)
		if err != nil {
			fmt.Println(err)
			return
		}
		if !s.Defined {
			continue
		}
		eligible++
		if s.Lower < minLower || s.Body > maxBody {
			continue
		}
		candidates++ // Candidate exists at t irrespective of the future label.
		if i+1 == result.Len() {
			pending++
			fmt.Printf("candidate=%02d pending label\n", i)
			continue
		}
		if !valid[i+1] {
			unavailable++
			fmt.Printf("candidate=%02d label gap=%02d\n", i, i+1)
			continue
		}
		delta := bars[i+1].Close - bars[i].Close // Both close prices have now been admitted.
		baselineLoss += math.Abs(delta - baselineDelta)
		alternativeLoss += math.Abs(delta - alternativeDelta)
		matured++
		fmt.Printf("candidate=%02d label_at=%02d actual=%+.0f\n", i, i+1, delta)
	}
	fmt.Printf("slots=%d eligible=%d candidates=%d matured=%d gaps=%d pending=%d\n", result.Len(), eligible, candidates, matured, unavailable, pending)
	if matured != 0 {
		fmt.Printf("paired MAE baseline=%.2f alternative=%.2f\n", baselineLoss/float64(matured), alternativeLoss/float64(matured))
	}
	// Output:
	// candidate=00 label_at=01 actual=+3
	// candidate=02 label gap=03
	// candidate=04 label_at=05 actual=+5
	// candidate=07 label_at=08 actual=-3
	// candidate=10 label_at=11 actual=+1
	// candidate=13 label_at=14 actual=-3
	// candidate=15 pending label
	// slots=16 eligible=14 candidates=7 matured=5 gaps=1 pending=1
	// paired MAE baseline=3.00 alternative=3.00
}

// ExampleDescribe_extremeRange demonstrates the numeric acceptance gate used before deploying a feed adapter.
// Unlike the engineered price scenarios, these are deliberate binary64 boundary witnesses.
//
// Process:
//   - Exercise opposite maximum finite endpoints, subnormal bodies and near-adjacent large prices.
//   - Read exact direction independently of rounded ratios; compare a normal/subnormal transition.
//   - Treat canonical positive zero as a representation guarantee, not proof of equal endpoints.
//
// Complexity:
//   - Each call is O(1) for binary64 with fixed-size stack work buffers.
//
// AI-Hints:
//   - Do not extrapolate the synthetic extreme prices to actual market ranges or normalize by High.
func ExampleDescribe_extremeRange() {
	m, u := math.MaxFloat64, math.SmallestNonzeroFloat64
	cases := []struct {
		name string
		bar  candleshape.Bar
	}{
		{"opposite extremes", candleshape.Bar{Open: 0, High: m, Low: -m, Close: m}},
		{"vanishing bullish body", candleshape.Bar{Open: 0, High: m, Low: -m, Close: u}},
		{"vanishing bearish body", candleshape.Bar{Open: u, High: m, Low: -m, Close: 0}},
		{"adjacent large prices", candleshape.Bar{Open: 1e16, High: 1e16 + 8, Low: 1e16 - 2, Close: 1e16 + 2}},
		{"subnormal price grid", candleshape.Bar{Open: u, High: 3 * u, Low: 0, Close: 2 * u}},
	}
	for _, tc := range cases {
		b := tc.bar
		s, err := candleshape.DescribeOHLC(b.Open, b.High, b.Low, b.Close)
		if err != nil {
			fmt.Println(err)
			return
		}
		fmt.Printf("%s: %.3f %.3f %.3f dir=%+d body-negative-zero=%t\n", tc.name, s.Body, s.Upper, s.Lower, s.Direction, math.Signbit(s.Body) && s.Body == 0)
	}
	// Output:
	// opposite extremes: 0.500 0.000 0.500 dir=+1 body-negative-zero=false
	// vanishing bullish body: 0.000 0.500 0.500 dir=+1 body-negative-zero=false
	// vanishing bearish body: 0.000 0.500 0.500 dir=-1 body-negative-zero=false
	// adjacent large prices: 0.200 0.600 0.200 dir=+1 body-negative-zero=false
	// subnormal price grid: 0.333 0.333 0.333 dir=+1 body-negative-zero=false
}

// ExampleAnalyzeOHLC_featureStoreRevision demonstrates column-oriented ingestion and isolated revision replay.
// A feature store receives twelve finalized hourly power-market price bars, including negative quotes.
//
// Scenario:
//   - An exchange-style source exposes four price columns and an availability bitmap.
//   - One missing slot is not read; a later correction updates only one completed source bar.
//   - The original result remains the audit revision; the corrected suffix is recomputed separately.
//
// Process:
//   - AnalyzeOHLC reads aligned columns without a transposition buffer.
//   - Clone creates an independent revision artifact, preserving all missing/flat states.
//   - SeriesOHLC recomputes the corrected suffix; At queries both versions at the same original slot.
//
// Complexity:
//   - O(n) initial scan and clone; O(n-split) suffix replay, no historical kernel state.
//
// AI-Hints:
//   - The revision ID, source hash, units and publication time belong to the feature store, not Result.
func ExampleAnalyzeOHLC_featureStoreRevision() {
	open := []float64{42, 38, 21, 4, math.NaN(), -12, -8, 3, 15, 25, 30, 36}
	high := []float64{45, 42, 25, 12, math.Inf(1), -5, 5, 9, 25, 32, 35, 45}
	low := []float64{35, 18, 0, -15, 1, -22, -20, -10, 10, 21, 25, 32}
	closePrices := []float64{38, 21, 4, -8, math.NaN(), -8, 3, 8, 23, 30, 34, 42}
	valid := []bool{true, true, true, true, false, true, true, true, true, true, true, true}
	ctx := context.Background()
	original, err := candleshape.AnalyzeOHLC(ctx, open, high, low, closePrices, valid)
	if err != nil {
		fmt.Println(err)
		return
	}
	// The caller publishes a separate revision rather than editing a committed feature artifact.
	const split = 8
	closePrices[split] = 17 // An explicitly revised source observation, still inside its bounds.
	suffix, err := candleshape.SeriesOHLC(ctx, open[split:], high[split:], low[split:], closePrices[split:], valid[split:])
	if err != nil {
		fmt.Println(err)
		return
	}
	revised := original.Clone()
	copy(revised.Shapes[split:], suffix)
	full, err := candleshape.AnalyzeOHLC(ctx, open, high, low, closePrices, valid)
	if err != nil {
		fmt.Println(err)
		return
	}
	prefixEqual, fullEqual := true, true
	for i := range revised.Shapes {
		if i < split && original.Shapes[i] != revised.Shapes[i] {
			prefixEqual = false
		}
		if revised.Shapes[i] != full.Shapes[i] {
			fullEqual = false
		}
	}
	before, err := original.At(split)
	if err != nil {
		fmt.Println(err)
		return
	}
	after, err := revised.At(split)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("slots=%d replayed=%d gap-valid=%t\n", original.Len(), len(suffix), revised.Shapes[4].Valid)
	fmt.Printf("slot=%d old-body=%.3f new-body=%.3f\n", split, before.Body, after.Body)
	fmt.Printf("prefix-unchanged=%t full-replay-match=%t\n", prefixEqual, fullEqual)
	// Output:
	// slots=12 replayed=4 gap-valid=false
	// slot=8 old-body=0.533 new-body=0.133
	// prefix-unchanged=true full-replay-match=true
}
