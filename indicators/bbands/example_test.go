// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test demonstrates complete offline analytical workflows.
// Historical observations carry explicit provenance; constructed incident replays are labeled.
package bbands_test

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/bbands"
)

// ExampleCompute_squeeze builds a causal volatility-compression feature for a market scanner.
// It distinguishes contraction of the relative width from the direction of a later excursion.
//
// Scenario:
//   - A research service receives successive completed session closes for a liquid instrument.
//   - The constructed replay moves from a wide trading range to a narrow range, then expands.
//   - The scanner records a new 10-observation low in Bandwidth, not a forecast of direction.
//
// Process:
//   - Use ComputeClassic (20 observations, population variance, multiplier 2).
//   - Compare each defined width with the ten strictly preceding defined widths.
//   - Report the first compression and a subsequent above-band observation only when the
//     preceding bar was compressed and the current width grows. The current bar is not used
//     to define its own prior minimum.
//
// Use case: emit a reproducible regime feature for subsequent research or human review.
// Complexity: O(n*20+n*10) time, O(n) aligned output, constant scan state.
// AI-Hints: the synthetic sequence is not historical data or a trading recommendation;
// session availability must be established upstream, and a full-window band includes the current bar.
func ExampleCompute_squeeze() {
	// Construct a controlled session-close replay in price units; no future prices enter a window.
	closes := []float64{
		96.00, 104.00, 97.00, 103.00, 95.50, 104.50, 96.50, 103.50, 97.00, 103.00,
		95.00, 105.00, 96.00, 104.00, 97.50, 102.50, 96.00, 104.00, 98.00, 102.00,
		99.00, 101.00, 99.50, 100.50, 99.60, 100.40, 99.70, 100.30, 99.80, 100.20,
		99.85, 100.15, 99.90, 100.10, 99.95, 100.05, 99.98, 100.02, 100.00, 100.00,
		100.00, 107.00, 106.50, 106.80,
	}
	// Explicitly choose the conventional policy instead of silently defaulting Options{}.
	r, err := bbands.ComputeClassic(context.Background(), closes)
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	const lookback = 10 // Number of preceding valid widths, not ten calendar days.
	previousSqueeze := false
	for i := lookback; i < len(closes); i++ {
		// Emit an expansion only if the immediately preceding observation was compressed.
		if previousSqueeze && r.BandwidthValid[i] && r.Bandwidth[i] > r.Bandwidth[i-1] && r.PercentBValid[i] && r.PercentB[i] > 1 {
			fmt.Printf("expansion session=%d close=%.2f position=%.3f width=%.4f prior-width=%.4f\n", i+1, closes[i], r.PercentB[i], r.Bandwidth[i], r.Bandwidth[i-1])
		}
		// Establish the trailing reference without including the current width.
		minimum := math.Inf(1)
		ready := r.BandwidthValid[i]
		for j := i - lookback; j < i; j++ {
			if !r.BandwidthValid[j] {
				ready = false // A missing width cannot stand in for a zero-width observation.
				break
			}
			minimum = math.Min(minimum, r.Bandwidth[j])
		}
		squeeze := ready && r.Bandwidth[i] < minimum
		if squeeze && !previousSqueeze {
			fmt.Printf("compression session=%d width=%.4f prior-min=%.4f\n", i+1, r.Bandwidth[i], minimum)
		}
		previousSqueeze = squeeze // Advance causal state after evaluating the current observation.
	}
	// Output:
	// compression session=30 width=0.1049 prior-min=0.1080
	// expansion session=42 close=107.00 position=1.576 width=0.0616 prior-width=0.0130
}

// ExampleCompute_breakout routes unusually large positive and negative price excursions
// to separate review queues without destroying their magnitude by clamping PercentB.
//
// Scenario:
//   - A synthetic five-minute energy-contract close replay includes a sharp upward repricing
//     and a later downward repricing after a new stable range has formed.
//   - A market-data surveillance service wants to review excursions more than 0.10 band-width
//     units beyond either mathematical boundary, not every ordinary band touch.
//
// Process:
//   - Select an eight-observation population window and explicit k=1.5.
//   - Scan every defined position; calculate distance outside [0,1] using the ratio itself.
//   - Emit direction, close and excess for review; do not generate an order.
//
// Complexity: O(n*P) time, O(n) aligned result and O(1) review counters.
// AI-Hints: a current-inclusive excursion is not a breakout through a prior-only channel;
// the review threshold is external application policy, not an internal indicator clamp.
func ExampleCompute_breakout() {
	// Controlled replay of a positive-price energy instrument, in USD per unit.
	closes := []float64{
		79.90, 80.10, 79.95, 80.05, 80.15, 79.85, 80.00, 80.05,
		83.40, 83.10, 83.25, 83.30, 83.20, 83.35, 83.10, 83.25,
		79.10, 79.25, 79.15, 79.30, 79.20, 79.25, 79.15, 79.20,
	}
	const (
		period       = 8
		multiplier   = 1.5
		reviewExcess = 0.10
	)
	r, err := bbands.ComputePopulation(context.Background(), closes, period, multiplier)
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	var above, below int
	for i, position := range r.PercentB {
		// Warmup and exact flat windows have no usable relative position.
		if !r.PercentBValid[i] {
			continue
		}
		// Express excess in dimensionless band-width units; preserve its direction separately.
		switch {
		case position > 1+reviewExcess:
			above++
			fmt.Printf("review bar=%02d above close=%.2f position=%.3f excess=%.3f\n", i+1, closes[i], position, position-1)
		case position < -reviewExcess:
			below++
			fmt.Printf("review bar=%02d below close=%.2f position=%.3f excess=%.3f\n", i+1, closes[i], position, -position)
		}
	}
	fmt.Printf("review totals above=%d below=%d\n", above, below)
	// Output:
	// review bar=09 above close=83.40 position=1.379 excess=0.379
	// review bar=17 below close=79.10 position=-0.380 excess=0.380
	// review totals above=1 below=1
}

// ExampleCompute_spreadMasks demonstrates risk-feature availability on observed energy prices
// and explicitly labeled flat-spread controls, rather than treating every finite zero as missing.
//
// Scenario:
//   - A commodity risk service monitors the WTI-minus-Brent spot-price basis in USD/barrel.
//   - The April 2020 stress episode produces strongly negative signed observations; a relative
//     width divided by a nonpositive mean is not a meaningful Bandwidth measurement.
//   - A downstream model can still use absolute bands and defined PercentB for the signed basis.
//
// Data provenance:
//   - U.S. Energy Information Administration, daily Cushing WTI and Europe Brent spot prices,
//     April 14 through May 7, 2020, common published observation dates only.
//   - https://www.eia.gov/dnav/pet/hist/RWTCD.htm
//   - https://www.eia.gov/dnav/pet/hist/rbrteD.htm
//   - Fixed historical values, not an as-of vintage or an executable arbitrage quote. Holidays
//     are not invented; the caller explicitly aligns common published dates before calculation.
//
// Process: subtract prices in integer cents, calculate a three-observation population band,
// inspect independent masks during stress and run separate synthetic flat positive/zero/negative controls.
// Complexity: O(n*3) time, O(n) result and basis storage.
// AI-Hints: do not divide rounded Upper-Lower by a negative or rounded-zero Middle;
// do not impute undefined derivatives as valid zero-valued features.
func ExampleCompute_spreadMasks() {
	// Each pair is one date-aligned published spot observation in integer USD cents/barrel.
	quotes := []struct {
		date       string
		wti, brent int
	}{
		{"2020-04-14", 2015, 2174}, {"2020-04-15", 1996, 1980},
		{"2020-04-16", 1982, 1869}, {"2020-04-17", 1831, 1975},
		{"2020-04-20", -3698, 1736}, {"2020-04-21", 891, 912},
		{"2020-04-22", 1364, 1377}, {"2020-04-23", 1506, 1506},
		{"2020-04-24", 1599, 1587}, {"2020-04-27", 1217, 1517},
		{"2020-04-28", 1240, 1560}, {"2020-04-29", 1504, 1786},
		{"2020-04-30", 1923, 1811}, {"2020-05-01", 1972, 1849},
		{"2020-05-04", 2047, 2040}, {"2020-05-05", 2456, 2546},
		{"2020-05-06", 2388, 2420}, {"2020-05-07", 2368, 2423},
	}
	basis := make([]float64, len(quotes))
	for i, q := range quotes {
		// Subtract exact cents first, then convert to the binary64 observation in USD/barrel.
		basis[i] = float64(q.wti-q.brent) / 100
	}
	const period = 3
	const multiplier = 2.0
	ctx := context.Background()
	r, err := bbands.ComputePopulation(ctx, basis, period, multiplier)
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	// Inspect the last common observation before the price shock, the shock, and recovery.
	for _, i := range []int{3, 4, 8, 14, 17} {
		if !r.Valid[i] || !r.PercentBValid[i] {
			fmt.Println("absolute feature unavailable:", quotes[i].date)
			return
		}
		fmt.Printf("%s basis=%+.2f center=%+.4f position=%.3f width-ready=%t", quotes[i].date, basis[i], r.Middle[i], r.PercentB[i], r.BandwidthValid[i])
		if r.BandwidthValid[i] {
			fmt.Printf(" width=%.4f\n", r.Bandwidth[i])
		} else {
			fmt.Println(" width=unavailable")
		}
	}
	// Separate synthetic controls model a locked basis, not additional historical observations.
	for _, level := range []float64{0.25, 0, -0.25} {
		flat, err := bbands.ComputePopulation(ctx, []float64{level, level, level}, period, multiplier)
		if err != nil {
			fmt.Println("control:", err)
			return
		}
		i := period - 1
		fmt.Printf("flat=%+.2f bands=%t position-ready=%t width-ready=%t width=%.1f\n", level, flat.Valid[i], flat.PercentBValid[i], flat.BandwidthValid[i], flat.Bandwidth[i])
	}
	// Output:
	// 2020-04-17 basis=-1.44 center=-0.0500 position=0.172 width-ready=false width=unavailable
	// 2020-04-20 basis=-54.34 center=-18.2167 position=0.147 width-ready=false width=unavailable
	// 2020-04-24 basis=+0.12 center=-0.0033 position=0.802 width-ready=false width=unavailable
	// 2020-05-04 basis=+0.07 center=+0.8067 position=0.148 width-ready=true width=2.5926
	// 2020-05-07 basis=-0.55 center=-0.5900 position=0.542 width-ready=false width=unavailable
	// flat=+0.25 bands=true position-ready=false width-ready=true width=0.0
	// flat=+0.00 bands=true position-ready=false width-ready=false width=0.0
	// flat=-0.25 bands=true position-ready=false width-ready=false width=0.0
}

// ExampleCompute_roundedBands demonstrates a numerical boundary in a long-running instrument.
// Exact represented counter observations can have a small spread relative to their large origin.
//
// Scenario: a diagnostic replay retains three representable elapsed-nanosecond counter readings
// near 10^16. A narrow calibration band is sub-ULP at this origin, so a display-only consumer
// would incorrectly classify the last observation as a constant-window event.
// Process: use explicit P=3, DDOF=0 and k=0.1, compare displayed bands and then consume the
// independently computed derivative masks. This is a deliberately minimal numerical law example.
// Complexity: O(P) time for one window, O(P) aligned result.
// AI-Hints: the input must already preserve required resolution; this package cannot restore
// integer counter bits lost before conversion to float64. Bandwidth is origin-dependent.
func ExampleCompute_roundedBands() {
	// The increments are representable at this binary64 origin; no timestamp subtraction is implied.
	x := []float64{1e16, 1e16, 1e16 + 2}
	r, err := bbands.Compute(context.Background(), x, bbands.Options{Period: 3, DDOF: 0, Multiplier: 0.1})
	if err != nil {
		fmt.Println("compute:", err)
		return
	}
	i := len(x) - 1
	// Display equality cannot determine dispersion; consult the independently calculated masks.
	fmt.Printf("displayed bands coincide=%t\n", r.Valid[i] && r.Lower[i] == r.Middle[i] && r.Middle[i] == r.Upper[i])
	fmt.Printf("position ready=%t %%b=%.6f\n", r.PercentBValid[i], r.PercentB[i])
	fmt.Printf("width ready=%t BW=%.6e\n", r.BandwidthValid[i], r.Bandwidth[i])
	// Output:
	// displayed bands coincide=true
	// position ready=true %b=7.571068
	// width ready=true BW=1.885618e-17
}

// ExampleCompute_estimatorPolicy compares explicit population and sample policies in service monitoring.
// A reporting pipeline must preserve the estimator used by a dashboard or operational rule.
//
// Scenario:
//   - A constructed checkout-service incident replay contains consecutive one-minute p99 latency
//     measurements in milliseconds, followed by increasing latency during a dependency slowdown.
//   - The operational budget is 152 ms; the on-call report compares descriptive bands against it.
//   - The population configuration summarizes the observed window; the sample configuration
//     uses a P-1 variance denominator. Neither band estimates a latency percentile or predicts an SLO.
//
// Process: calculate both policies on the same history, then report center, upper band, relative
// width and whether the current observed p99 exceeds the external latency budget.
// Complexity: two O(nP) batch calculations, O(n) storage for each result.
// AI-Hints: do not confuse Bandwidth with milliseconds or infer 95% future SLO coverage from k=2.
func ExampleCompute_estimatorPolicy() {
	// Fixed synthetic monitoring replay in milliseconds, not production service telemetry.
	latency := []float64{
		90, 92, 91, 94, 90, 93, 95, 96, 92, 91, 94, 95,
		95, 98, 96, 99, 100, 101, 104, 107, 110, 116, 128, 150,
	}
	const (
		period     = 6
		multiplier = 2.0
		budgetMS   = 152.0
	)
	ctx := context.Background()
	pop, err := bbands.ComputePopulation(ctx, latency, period, multiplier)
	if err != nil {
		fmt.Println("population:", err)
		return
	}
	sample, err := bbands.ComputeSample(ctx, latency, period, multiplier)
	if err != nil {
		fmt.Println("sample:", err)
		return
	}
	i := len(latency) - 1
	// Gate the displayed bands and relative widths separately before producing the report.
	if !pop.Valid[i] || !sample.Valid[i] || !pop.BandwidthValid[i] || !sample.BandwidthValid[i] {
		fmt.Println("monitoring feature unavailable")
		return
	}
	fmt.Printf("minute=%d p99=%.0fms budget=%.0fms center=%.2fms\n", i+1, latency[i], budgetMS, pop.Middle[i])
	fmt.Printf("population upper=%.2fms width=%.4f above-budget=%t\n", pop.Upper[i], pop.Bandwidth[i], pop.Upper[i] > budgetMS)
	fmt.Printf("sample upper=%.2fms width=%.4f above-budget=%t\n", sample.Upper[i], sample.Bandwidth[i], sample.Upper[i] > budgetMS)
	fmt.Printf("observed breach=%t (strict > budget)\n", latency[i] > budgetMS)
	// Output:
	// minute=24 p99=150ms budget=152ms center=119.17ms
	// population upper=150.80ms width=0.5309 above-budget=false
	// sample upper=153.82ms width=0.5815 above-budget=true
	// observed breach=false (strict > budget)
}
