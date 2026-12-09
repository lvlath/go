// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test demonstrates event-based market research and archival workflows.
// Prices are deterministic engineered fixtures, not exchange-audited historical observations.
// AI-Hints: preserve original close times and never present a geometric event as a trade fill.
package fvg_test

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/lvlath/go/market/fvg"
)

// ExampleDetect_openingDrive demonstrates a causal macro-release research feed.
// A Nasdaq futures desk needs reproducible price-dislocation markers for a later event study.
//
// Scenario:
//   - Twelve five-minute NQ-like bars cover the opening hour of a volatile US session.
//   - A research policy requires 80 exchange-style 0.25-point ticks of separation.
//   - The event archive records the third bar's close, not the first bar or middle impulse.
//
// Process:
//   - Build the closed-bar snapshot and convert ticks to absolute price units.
//   - Compare the pre-confirmation prefix, the newly closed prefix and the archived history.
//   - Emit a versioned market/timeframe/close/direction key with original zone endpoints.
//
// Use case:
//   - Join events to news timestamps and later observations without a look-ahead timestamp.
//   - The interval is evidence of a geometric pattern, not of an executable price or a causal news effect.
//
// Complexity:
//   - Each Detect invocation takes O(n) time and O(g) event storage; the three scans here demonstrate replay parity.
func ExampleDetect_openingDrive() {
	const (
		market       = "NQ"
		version      = "research-v1"
		barDuration  = 5 * time.Minute
		tickSize     = 0.25
		minimumTicks = 80
	)
	// High/low ranges preserve volatility and overlapping candles, rather than point prices.
	high := []float64{20010, 20013, 20012, 20015, 20014, 20044, 20058, 20056, 20055, 20048, 20035, 20022}
	low := []float64{20000, 20005, 20004, 20008, 20009, 20012, 20040, 20043, 20042, 20032, 20020, 20010}
	openTime := time.Date(2026, time.November, 24, 14, 30, 0, 0, time.UTC)
	ctx := context.Background()
	minimumWidth := minimumTicks * tickSize

	// Before the seventh bar closes, the candidate interval is not yet observable.
	before, err := fvg.DetectWithMinimumWidth(ctx, high[:6], low[:6], minimumWidth)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	confirmed, err := fvg.DetectWithMinimumWidth(ctx, high[:7], low[:7], minimumWidth)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	archive, err := fvg.Detect(ctx, high, low, fvg.Options{MinimumWidth: minimumWidth})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// A later retracement must not rewrite the already available event record.
	fmt.Printf("before-close=%d at-close=%d archive=%d preserved=%t\n", len(before), len(confirmed), len(archive), slices.Equal(confirmed, archive))
	for _, event := range confirmed {
		// Bars are indexed from zero, but their close occurs one duration after their open.
		closeTime := openTime.Add(time.Duration(event.ConfirmedAt+1) * barDuration)
		fmt.Printf("%s/%s/5m/%s/%d zone=[%.2f,%.2f]\n", version, market, closeTime.Format(time.RFC3339), event.Direction, event.Lower, event.Upper)
		// Tick-aligned endpoints in this fixture permit an exact display width; it is not a second filter.
		fmt.Printf("display-width=%.0f ticks; available only after close\n", (event.Upper-event.Lower)/tickSize)
	}

	// Output:
	// before-close=0 at-close=1 archive=1 preserved=true
	// research-v1/NQ/5m/2026-11-24T15:05:00Z/1 zone=[20014.00,20040.00]
	// display-width=104 ticks; available only after close
}

// ExampleDetect_chunks demonstrates deterministic parallel archival replay.
// A historical feature store can process independent partitions without missing boundary events.
//
// Scenario:
//   - Twenty synthetic hourly price ranges contain rising, falling and recovering regimes.
//   - Four workers own disjoint five-bar core ranges and receive at most two preceding bars.
//   - The archive requires exact serial/parallel event identity and ordered publication.
//
// Process:
//   - Compute a serial reference from all bars.
//   - Run each chunk independently with the same explicit width policy and overlap.
//   - Translate all three indices, enforce ownership, then merge by partition index.
//
// Use case:
//   - Backfill a partitioned feature store without duplicate events or seam losses.
//   - Production runners should bound workers, validate global chronology and retain data-version keys.
//
// Complexity:
//   - Total work O(n+2c+g) for c chunks; extra merge storage O(g+c).
func ExampleDetect_chunks() {
	const (
		chunkSize = 5
		workers   = 4
		halfRange = 0.5
	)
	centers := []float64{100, 101, 103, 104, 106, 107, 105, 102, 99, 98, 101, 104, 107, 108, 110, 105, 103, 100, 102, 106}
	high, low := make([]float64, len(centers)), make([]float64, len(centers))
	for i, center := range centers {
		high[i], low[i] = center+halfRange, center-halfRange
	}
	ctx := context.Background()
	opts := fvg.Options{MinimumWidth: 2}
	serial, err := fvg.Detect(ctx, high, low, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Distinct result slots avoid concurrent append and make completion order irrelevant.
	type partition struct {
		gaps []fvg.Gap
		err  error
	}
	var parts [workers]partition
	var wg sync.WaitGroup
	for k := range parts {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			start, end := k*chunkSize, min(len(high), (k+1)*chunkSize)
			base := max(0, start-2)
			local, err := fvg.Detect(ctx, high[base:end], low[base:end], opts)
			if err != nil {
				parts[k].err = err
				return
			}

			// Convert local coordinates before applying the core ownership rule.
			owned := make([]fvg.Gap, 0, len(local))
			for _, event := range local {
				event.First += base
				event.Middle += base
				event.ConfirmedAt += base
				if event.ConfirmedAt >= start && event.ConfirmedAt < end {
					owned = append(owned, event)
				}
			}
			parts[k].gaps = owned
		}(k)
	}
	wg.Wait()

	// Reject the entire batch before publishing any partition if a worker failed.
	for _, part := range parts {
		if part.err != nil {
			fmt.Println("error:", part.err)
			return
		}
	}
	merged := make([]fvg.Gap, 0, len(serial))
	for k, part := range parts {
		fmt.Printf("partition=%d core=[%d,%d) events=%d\n", k, k*chunkSize, (k+1)*chunkSize, len(part.gaps))
		merged = append(merged, part.gaps...)
	}
	fmt.Printf("serial=%d parallel=%d identical=%t\n", len(serial), len(merged), slices.Equal(serial, merged))
	for _, event := range merged {
		if event.ConfirmedAt%chunkSize == 0 {
			fmt.Printf("seam confirmation=%d first=%d zone=[%.1f,%.1f]\n", event.ConfirmedAt, event.First, event.Lower, event.Upper)
		}
	}

	// Output:
	// partition=0 core=[0,5) events=3
	// partition=1 core=[5,10) events=4
	// partition=2 core=[10,15) events=4
	// partition=3 core=[15,20) events=4
	// serial=15 parallel=15 identical=true
	// seam confirmation=5 first=3 zone=[104.5,106.5]
	// seam confirmation=15 first=13 zone=[105.5,107.5]
}

// ExampleDetect_crossAsset demonstrates a cross-instrument bearish dislocation screen.
// A risk-monitoring service needs a scale-aware shortlist rather than one absolute threshold for every asset.
//
// Scenario:
//   - Fifty named crypto-style markets have illustrative pre-window reference quotes.
//   - Twelve one-minute bars contain normal microstructure ranges and a controlled downside shock.
//   - A 25-basis-point cutoff is converted once per market using the already-known reference quote.
//
// Process:
//   - Build high/low series in each market's native price units.
//   - Request only bearish events through DetectBearish, retaining all input validation.
//   - Aggregate instrument-level alert counts and retain the first three keys for inspection.
//
// Use case:
//   - Feed a risk dashboard or research queue with confirmed downside interval geometry.
//   - This is not a live market snapshot or a claim about actual crash probabilities.
//
// Complexity:
//   - O(m*n+g) total work for m markets, n bars each and g canonical events; one market is processed at a time.
func ExampleDetect_crossAsset() {
	const (
		basisPoints  = 10000.0
		minimumBPS   = 25.0
		halfRangeBPS = 2.0
	)
	// Reference prices are engineered for scale diversity, from large BTC quotes to small token quotes.
	universe := []struct {
		symbol    string
		reference float64
	}{
		{"BTC", 95000}, {"ETH", 3400}, {"SOL", 180}, {"BNB", 650}, {"XRP", 2.1},
		{"ADA", 0.72}, {"DOGE", 0.17}, {"AVAX", 35}, {"LINK", 19}, {"DOT", 6.5},
		{"LTC", 105}, {"BCH", 420}, {"UNI", 10}, {"ATOM", 7}, {"NEAR", 4.8},
		{"APT", 8}, {"SUI", 3.2}, {"ARB", 0.85}, {"OP", 1.9}, {"INJ", 24},
		{"FIL", 5.2}, {"ICP", 11}, {"ETC", 26}, {"AAVE", 220}, {"ALGO", 0.25},
		{"XLM", 0.33}, {"HBAR", 0.22}, {"VET", 0.04}, {"GRT", 0.18}, {"MKR", 1500},
		{"TRX", 0.25}, {"TON", 5}, {"KAS", 0.12}, {"SEI", 0.35}, {"TIA", 6},
		{"RUNE", 4}, {"IMX", 1.4}, {"FET", 1.2}, {"STX", 1.7}, {"LDO", 1.6},
		{"CRV", 0.8}, {"COMP", 75}, {"SNX", 1.7}, {"ENS", 25}, {"ZEC", 55},
		{"EGLD", 32}, {"XTZ", 0.95}, {"KAVA", 0.5}, {"ZIL", 0.022}, {"IOTA", 0.3},
	}
	ctx := context.Background()
	marketsWithAlerts, totalEvents := 0, 0
	for i, market := range universe {
		// A controlled shock is applied to every fifth market; others provide negative controls.
		shock := 12.0
		switch i % 5 {
		case 0:
			shock = 68
		case 1:
			shock = 22
		}
		centerBPS := []float64{0, 1, -1, 2, 1, 0, -shock / 2, -shock, -shock + 1, -shock + 2, -shock + 1, -shock}
		high, low := make([]float64, len(centerBPS)), make([]float64, len(centerBPS))
		for j, center := range centerBPS {
			high[j] = market.reference * (1 + (center+halfRangeBPS)/basisPoints)
			low[j] = market.reference * (1 + (center-halfRangeBPS)/basisPoints)
		}
		// The policy uses the actual binary64 threshold produced by this caller-side conversion.
		minimum := market.reference * (minimumBPS / basisPoints)
		gaps, err := fvg.DetectBearish(ctx, high, low, fvg.Options{MinimumWidth: minimum})
		if err != nil {
			fmt.Printf("%s error: %v\n", market.symbol, err)
			return
		}
		if len(gaps) == 0 {
			continue
		}
		marketsWithAlerts++
		totalEvents += len(gaps)
		if marketsWithAlerts <= 3 {
			fmt.Printf("%s/USDT minimum=%.6g events=%d first-confirmation=%d\n", market.symbol, minimum, len(gaps), gaps[0].ConfirmedAt)
		}
	}
	fmt.Printf("scanned=%d markets-with-alerts=%d bearish-events=%d\n", len(universe), marketsWithAlerts, totalEvents)

	// Output:
	// BTC/USDT minimum=237.5 events=3 first-confirmation=6
	// ADA/USDT minimum=0.0018 events=3 first-confirmation=6
	// LTC/USDT minimum=0.2625 events=3 first-confirmation=6
	// scanned=50 markets-with-alerts=10 bearish-events=30
}

// ExampleDetectResult_signedSpread demonstrates signed-price dislocation reporting.
// An energy desk monitors an engineered front-minus-next calendar spread instead of outright prices.
//
// Scenario:
//   - Fourteen observed spread ranges include negative quotes, a transition through zero and a reversal.
//   - A 2 USD/barrel minimum separates material dislocations from small fluctuations.
//   - Two consumers need independently mutable event arrays for risk reporting and research annotation.
//
// Process:
//   - Validate the entire history and attach batch provenance via DetectResult.
//   - Clone the result for a second consumer without aliasing original interval records.
//   - Report each event and aggregate direction counts without interpreting zero as missing.
//
// Use case:
//   - Compare dislocation regimes in a signed spread, including contango/backwardation transitions.
//   - Spread OHLC must be observed from a synchronized spread series; leg extrema cannot be subtracted independently.
//
// Complexity:
//   - DetectResult O(n) time and O(g) output storage; independent Clone adds O(g) time and space.
func ExampleDetectResult_signedSpread() {
	high := []float64{-8.5, -7.75, -4.25, -3.75, -2.75, -0.75, 0.75, 1.25, 1, 0.5, -2.25, -3.25, -4.5, -4.25}
	low := []float64{-9.5, -8.75, -5.5, -4.5, -3.5, -1.75, -0.25, 0.25, 0, -0.5, -3.25, -4.25, -5.5, -5.25}
	result, err := fvg.DetectResult(context.Background(), high, low, fvg.Options{MinimumWidth: 2})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if result.IsNil() {
		fmt.Println("missing result")
		return
	}
	// A separate scenario consumer can retain its own snapshot while the risk report uses the original.
	snapshot := result.Clone()
	bullish, bearish := 0, 0
	for _, event := range snapshot.Gaps {
		direction := "bullish"
		if event.Direction == fvg.Bearish {
			direction = "bearish"
			bearish++
		} else {
			bullish++
		}
		fmt.Printf("bar=%d %s [%.2f,%.2f] USD/bbl\n", event.ConfirmedAt, direction, event.Lower, event.Upper)
	}
	fmt.Printf("bars=%d minimum=%.2f bullish=%d bearish=%d\n", result.BarCount, result.Options.MinimumWidth, bullish, bearish)

	// Output:
	// bar=2 bullish [-8.50,-5.50] USD/bbl
	// bar=3 bullish [-7.75,-4.50] USD/bbl
	// bar=5 bullish [-3.75,-1.75] USD/bbl
	// bar=6 bullish [-2.75,-0.25] USD/bbl
	// bar=10 bearish [-2.25,0.00] USD/bbl
	// bar=11 bearish [-3.25,-0.50] USD/bbl
	// bars=14 minimum=2.00 bullish=4 bearish=2
}

// ExampleDetect_futureFill separates historical event discovery from outcome labeling.
// A research service must avoid survivorship bias when measuring later zone crossings.
//
// Scenario:
//   - Twenty-two engineered price ranges contain four bullish zones with different future paths.
//   - A fixed three-bar observation window is chosen before evaluating outcomes.
//   - The last event lacks a complete observation window and is marked right-censored.
//
// Process:
//   - Record the first event from the three-bar prefix and replay the complete history.
//   - In consumer code only, observe later low prices over a complete fixed horizon.
//   - Report full crossing, touch-only, untested or censored as separate outcomes.
//
// Use case:
//   - Build an event-study dataset without dropping filled events or treating incomplete observation as failure.
//   - OHLC crossing does not prove that an order could execute at the boundary; no trading state is maintained here.
//
// Complexity:
//   - Detection O(n); this illustrative consumer examines at most horizon*g later bars and keeps O(1) label state.
func ExampleDetect_futureFill() {
	const horizon = 3
	high := []float64{100, 104, 108, 109, 105, 104, 106, 112, 116, 117, 118, 119, 115, 121, 126, 125, 124, 123, 124, 128, 132, 131}
	low := []float64{98, 99, 106, 105, 101, 99, 102, 108, 112, 115, 114, 113, 110, 117, 122, 121, 120, 119, 120, 122, 130, 129}
	ctx := context.Background()
	opts := fvg.Options{MinimumWidth: 5}
	prefix, err := fvg.DetectBullish(ctx, high[:3], low[:3], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	all, err := fvg.DetectBullish(ctx, high, low, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// A crossing of the original zone does not remove it from the event archive.
	fmt.Printf("original-preserved=%t total=%d\n", len(prefix) == 1 && len(all) > 0 && prefix[0] == all[0], len(all))
	for _, event := range all {
		// This complete-window study excludes incomplete outcomes rather than misclassifying them.
		if len(low)-1-event.ConfirmedAt < horizon {
			fmt.Printf("confirmation=%d outcome=censored\n", event.ConfirmedAt)
			continue
		}
		outcome := "untested"
		// The confirmation bar itself cannot count as a future touch or crossing.
		for i := event.ConfirmedAt + 1; i <= event.ConfirmedAt+horizon; i++ {
			if low[i] <= event.Lower {
				outcome = "full-crossing"
				break
			}
			if low[i] <= event.Upper {
				outcome = "touch-only"
			}
		}
		fmt.Printf("confirmation=%d outcome=%s\n", event.ConfirmedAt, outcome)
	}

	// Output:
	// original-preserved=true total=4
	// confirmation=2 outcome=full-crossing
	// confirmation=8 outcome=untested
	// confirmation=14 outcome=touch-only
	// confirmation=20 outcome=censored
}
