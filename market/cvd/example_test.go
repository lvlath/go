// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File example_test.go demonstrates operational order-flow and data-quality workflows.
// All data is deterministic, market-shaped and synthetic, not an audited exchange history.
// AI-Hints: Never infer absorption, market coverage or predictive performance from CVD alone.

package cvd_test

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/market/cvd"
)

// ExampleCompute_divergence screens a gold-futures resistance retest for conflicting flow.
// The price is stored in exchange tick units; Volume is the number of contracts per execution.
// Scenario:
//   - A research analyst reviews a short resistance retest near 2350.0, with a 0.1 price tick.
//   - The tape advances through higher prices while repeated aggressive sales dominate volume.
//   - A conflict is admitted to a quote/depth investigation only if the classification is complete.
//
// Process:
//   - Build one aligned trade/price tape with normalized aggressor flags and an explicit origin.
//   - Compute every prefix with the strict exchange-label policy; keep the price timeline upstream.
//   - Compare price and CVD between successive observed highs and report the dominant signed flow.
//
// Use case:
//   - Identify candidates for passive-liquidity replenishment research, not automatic trade entries.
//
// Complexity:
//   - O(n) adapter and CVD time, O(n) output and aligned input storage.
//
// AI-Hints:
//   - Negative delta with rising price is not proof of hidden buying or absorption.
//   - Quote/depth synchronization, trade coverage and causal event ordering are separate requirements.
func ExampleCompute_divergence() {
	// Ordered synthetic executions near a resistance level; prices may repeat within a tick.
	tape := []struct {
		priceTick int
		side      cvd.Side
		contracts uint64
	}{
		{23500, cvd.Buy, 8}, {23500, cvd.Sell, 18}, {23501, cvd.Buy, 5}, {23500, cvd.Sell, 25},
		{23501, cvd.Sell, 16}, {23501, cvd.Buy, 9}, {23502, cvd.Sell, 32}, {23502, cvd.Buy, 7},
		{23502, cvd.Sell, 28}, {23503, cvd.Buy, 6}, {23502, cvd.Sell, 21}, {23503, cvd.Sell, 24},
		{23503, cvd.Buy, 11}, {23504, cvd.Sell, 30}, {23504, cvd.Buy, 4}, {23504, cvd.Sell, 19},
	}
	trades := make([]cvd.Trade, len(tape))
	reset := make([]bool, len(tape))
	reset[0] = true // The review window is an actual selected segment origin.
	for i, tick := range tape {
		trades[i] = cvd.Trade{Side: tick.side, Volume: tick.contracts}
	}
	result, err := cvd.ComputeStrict(context.Background(), trades, reset, cvd.ExchangeAggressor)
	if err != nil {
		fmt.Println("tape rejected:", err)
		return
	}

	// Compare only observed high advances, using the prefix that was available at each execution.
	// The fixture is bounded; arbitrary int64 endpoint subtraction also needs an overflow check.
	highIndex := 0
	for i := 1; i < len(tape); i++ {
		if tape[i].priceTick <= tape[highIndex].priceTick {
			continue // Repeated or lower prices do not establish a new observed high.
		}
		if result.Valid[i] && result.Complete[i] && result.Cumulative[i] < result.Cumulative[highIndex] {
			fmt.Printf("new-high=%d price-change=+%d ticks flow-change=%d contracts\n",
				tape[i].priceTick, tape[i].priceTick-tape[highIndex].priceTick,
				result.Cumulative[i]-result.Cumulative[highIndex])
		}
		highIndex = i // Move the baseline to the actual new high; do not backfill earlier events.
	}
	last := len(trades) - 1
	fmt.Printf("window executions=%d price-change=+%d ticks CVD=%d unknown=%d complete=%t\n",
		len(trades), tape[last].priceTick-tape[0].priceTick, result.Cumulative[last],
		result.UnknownVolume[last], result.Complete[last])
	fmt.Println("review=align quotes and depth; divergence alone is not absorption")

	// Output:
	// new-high=23501 price-change=+1 ticks flow-change=-13 contracts
	// new-high=23502 price-change=+1 ticks flow-change=-64 contracts
	// new-high=23503 price-change=+1 ticks flow-change=-15 contracts
	// new-high=23504 price-change=+1 ticks flow-change=-64 contracts
	// window executions=16 price-change=+4 ticks CVD=-163 unknown=0 complete=true
	// review=align quotes and depth; divergence alone is not absorption
}

// ExampleCompute_sessions reconciles session-anchored and daily CVD for a futures desk.
// A caller-provided calendar partition is retained independently of the volume arithmetic.
// Scenario:
//   - A synthetic gold-futures trading day has 50,000 European-session and 50,000 US-session executions.
//   - The desk wants each session's signed pressure and the whole day's signed balance.
//   - Different origins must not be confused when comparing the session-close statistics.
//
// Process:
//   - Generate two repeatable mixed-side execution patterns in integer contracts.
//   - Compute the session-anchored result and an independently day-anchored result.
//   - Report each session's first delta, closing CVD, and reconcile the daily closing balance.
//
// Complexity:
//   - O(n) time and O(n) output memory per Compute; two explicit batch calls are made.
//
// AI-Hints:
//   - Session transitions come from the upstream calendar, not a fixed UTC offset or CVD crossing zero.
//   - Do not sum session endpoints without ensuring disjoint records, identical units and provenance.
func ExampleCompute_sessions() {
	const sessionSize = 50000
	// Both sessions have purchases and sales; size distributions and aggressor pressure differ.
	europe := []cvd.Trade{
		{Side: cvd.Buy, Volume: 3}, {Side: cvd.Sell, Volume: 1}, {Side: cvd.Buy, Volume: 4}, {Side: cvd.Sell, Volume: 2},
		{Side: cvd.Buy, Volume: 2}, {Side: cvd.Sell, Volume: 1}, {Side: cvd.Buy, Volume: 5}, {Side: cvd.Sell, Volume: 2},
	}
	us := []cvd.Trade{
		{Side: cvd.Buy, Volume: 2}, {Side: cvd.Sell, Volume: 6}, {Side: cvd.Sell, Volume: 4}, {Side: cvd.Buy, Volume: 1},
		{Side: cvd.Sell, Volume: 5}, {Side: cvd.Buy, Volume: 3}, {Side: cvd.Sell, Volume: 2}, {Side: cvd.Buy, Volume: 1},
	}
	trades := make([]cvd.Trade, 2*sessionSize)
	sessionReset := make([]bool, len(trades))
	dayReset := make([]bool, len(trades))
	sessionReset[0], sessionReset[sessionSize], dayReset[0] = true, true, true
	for i := 0; i < sessionSize; i++ {
		trades[i] = europe[i%len(europe)] // Ordered executions from the first calendar segment.
		trades[sessionSize+i] = us[i%len(us)]
	}
	ctx := context.Background()
	bySession, err := cvd.ComputeStrict(ctx, trades, sessionReset, cvd.ExchangeAggressor)
	if err != nil {
		fmt.Println("session audit rejected:", err)
		return
	}
	byDay, err := cvd.Compute(ctx, trades, dayReset, cvd.Options{
		Method: cvd.ExchangeAggressor, UnknownPolicy: cvd.RejectUnknown,
	})
	if err != nil {
		fmt.Println("day audit rejected:", err)
		return
	}
	for i, name := range []string{"Europe", "US"} {
		first, last := i*sessionSize, (i+1)*sessionSize-1
		fmt.Printf("%s records=%d opening-delta=%d closing-CVD=%d complete=%t\n", name, sessionSize,
			bySession.Delta[first], bySession.Cumulative[last], bySession.Complete[last])
	}
	last := len(trades) - 1
	// These synthetic contract counts are small enough that the downstream addition is safe.
	pooled := bySession.Cumulative[sessionSize-1] + bySession.Cumulative[last]
	fmt.Printf("day records=%d closing-CVD=%d reconciled=%t\n", len(trades), byDay.Cumulative[last], pooled == byDay.Cumulative[last])

	// Output:
	// Europe records=50000 opening-delta=3 closing-CVD=50000 complete=true
	// US records=50000 opening-delta=2 closing-CVD=-62500 complete=true
	// day records=100000 closing-CVD=-12500 reconciled=true
}

// ExampleCompute_feedQuality distinguishes missing aggressor labels from missing executions.
// The monitoring service combines CVD's completeness mask with an independent sequence audit.
// Scenario:
//   - Three separately anchored feed partitions arrive from a synthetic market-data replay.
//   - The first has a missing aggressor flag with positive quantity; the second has a sequence gap.
//   - Only the third satisfies both the local classification and external sequence checks.
//
// Process:
//   - Retain sequence IDs upstream, normalize known and Unknown sides, and select TrackUnknown.
//   - Check sequence continuity within each declared partition and track the first incomplete index.
//   - Publish a classified-flow report only if both checks pass; otherwise route to reconciliation.
//
// Complexity:
//   - O(n) time for input assembly, CVD and sequence audit; O(n) aligned channels.
//
// AI-Hints:
//   - A missing entire execution is not represented by UnknownVolume unless a record actually exists.
//   - A reset restores local completeness but does not repair missing data in an older segment.
func ExampleCompute_feedQuality() {
	const partitionSize = 6
	tape := []struct {
		sequence int
		side     cvd.Side
		volume   uint64
	}{
		{101, cvd.Buy, 15}, {102, cvd.Unknown, 0}, {103, cvd.Sell, 9},
		{104, cvd.Unknown, 12}, {105, cvd.Buy, 8}, {106, cvd.Sell, 4},
		{201, cvd.Sell, 11}, {202, cvd.Buy, 20}, {203, cvd.Buy, 7},
		{205, cvd.Sell, 6}, {206, cvd.Buy, 4}, {207, cvd.Sell, 2},
		{301, cvd.Buy, 14}, {302, cvd.Sell, 7}, {303, cvd.Sell, 8},
		{304, cvd.Buy, 18}, {305, cvd.Buy, 5}, {306, cvd.Sell, 6},
	}
	trades := make([]cvd.Trade, len(tape))
	reset := make([]bool, len(tape))
	for i, tick := range tape {
		trades[i] = cvd.Trade{Side: tick.side, Volume: tick.volume}
		reset[i] = i%partitionSize == 0 // Each partition has an independently supplied origin.
	}
	result, err := cvd.ComputeTracked(context.Background(), trades, reset, cvd.ExchangeAggressor)
	if err != nil {
		fmt.Println("feed rejected:", err)
		return
	}
	// The replay manifest declares inclusive sequence endpoints for each partition.
	// A contiguous interior alone would not detect lost opening or closing records.
	expected := [][2]int{{101, 106}, {201, 207}, {301, 306}}
	for first := 0; first < len(tape); first += partitionSize {
		last := first + partitionSize - 1
		bounds := expected[first/partitionSize]
		sequenceOK := tape[first].sequence == bounds[0] && tape[last].sequence == bounds[1] &&
			last-first+1 == bounds[1]-bounds[0]+1
		firstIncomplete := -1
		for i := first; i <= last; i++ {
			if i > first && tape[i].sequence != tape[i-1].sequence+1 {
				sequenceOK = false // External sequence evidence cannot be recovered from CVD.
			}
			if firstIncomplete < 0 && !result.Complete[i] {
				firstIncomplete = tape[i].sequence
			}
		}
		release := result.Valid[last] && result.Complete[last] && sequenceOK
		fmt.Printf("partition=%d CVD=%d unknown=%d first-incomplete=%d valid=%t complete=%t sequence-ok=%t release=%t\n",
			first/partitionSize+1, result.Cumulative[last], result.UnknownVolume[last], firstIncomplete,
			result.Valid[last], result.Complete[last], sequenceOK, release)
	}
	// Sequence admission here uses a synthetic manifest; real feeds also need venue-specific coverage evidence.

	// Output:
	// partition=1 CVD=10 unknown=12 first-incomplete=104 valid=true complete=false sequence-ok=true release=false
	// partition=2 CVD=12 unknown=0 first-incomplete=-1 valid=true complete=true sequence-ok=false release=false
	// partition=3 CVD=16 unknown=0 first-incomplete=-1 valid=true complete=true sequence-ok=true release=true
}

// ExampleCompute_proxy compares exchange aggressor flow with a signed interval-volume approximation.
// A migration audit must not silently substitute one source for the other in a historical feature store.
// Scenario:
//   - Twelve synthetic one-minute intervals each contain four executions with exchange side labels.
//   - A legacy archive retains only interval volume and an upstream price-direction sign.
//   - The two artifacts can agree on executed volume while disagreeing on net direction.
//
// Process:
//   - Preserve actual executions and separately build one proxy record per minute from the supplied sign.
//   - Compute two strict results with distinct Method values and comparable whole-window origins.
//   - Compare interval-end prefixes and report total signed-volume disagreement with provenance intact.
//
// Complexity:
//   - O(n) time and O(n) storage for execution records and both output artifacts.
//
// AI-Hints:
//   - Do not align a 48-record execution array directly with a 12-record interval array.
//   - A complete proxy remains a proxy; keep classifier and interval metadata outside CVD.
func ExampleCompute_proxy() {
	// Ordered four-trade minute records: buy, sell, buy, sell; quantities are contracts.
	lots := [][4]uint64{
		{10, 20, 5, 15}, {8, 18, 6, 12}, {13, 21, 7, 14}, {6, 15, 8, 13},
		{11, 25, 9, 18}, {12, 17, 5, 11}, {7, 16, 10, 20}, {9, 23, 6, 17},
		{14, 20, 8, 15}, {5, 12, 9, 16}, {8, 22, 7, 18}, {10, 19, 6, 14},
	}
	// The legacy archive has these already assigned signed interval directions.
	proxySides := []cvd.Side{cvd.Buy, cvd.Buy, cvd.Sell, cvd.Buy, cvd.Buy, cvd.Sell, cvd.Buy, cvd.Buy, cvd.Sell, cvd.Buy, cvd.Sell, cvd.Buy}
	sides := [4]cvd.Side{cvd.Buy, cvd.Sell, cvd.Buy, cvd.Sell}
	executions := make([]cvd.Trade, 0, len(lots)*len(sides))
	proxy := make([]cvd.Trade, len(lots))
	var total uint64
	for minute, quantities := range lots {
		var volume uint64
		for i, quantity := range quantities {
			executions = append(executions, cvd.Trade{Side: sides[i], Volume: quantity})
			volume += quantity // The bounded fixture cannot overflow; a live adapter must check this sum.
		}
		proxy[minute] = cvd.Trade{Side: proxySides[minute], Volume: volume}
		total += volume
	}
	executionReset, proxyReset := make([]bool, len(executions)), make([]bool, len(proxy))
	executionReset[0], proxyReset[0] = true, true
	ctx := context.Background()
	exact, err := cvd.ComputeStrict(ctx, executions, executionReset, cvd.ExchangeAggressor)
	if err != nil {
		fmt.Println("execution artifact rejected:", err)
		return
	}
	approx, err := cvd.ComputeStrict(ctx, proxy, proxyReset, cvd.IntrabarProxy)
	if err != nil {
		fmt.Println("proxy artifact rejected:", err)
		return
	}
	// Match only interval-end indices; both artifacts cover the same synthetic quantity and time span.
	for _, minute := range []int{2, 5, 8, 11} {
		lastExecution := (minute+1)*len(sides) - 1
		fmt.Printf("minute=%d exchange-CVD=%d proxy-CVD=%d\n", minute+1, exact.Cumulative[lastExecution], approx.Cumulative[minute])
	}
	fmt.Printf("quantity=%d exchange-label=%t proxy-label=%t proxy-complete=%t\n", total,
		exact.Method == cvd.ExchangeAggressor, approx.Method == cvd.IntrabarProxy, approx.Complete[len(proxy)-1])
	fmt.Println("migration=retain separate feature identities")

	// Output:
	// minute=3 exchange-CVD=-51 proxy-CVD=39
	// minute=6 exchange-CVD=-99 proxy-CVD=99
	// minute=9 exchange-CVD=-156 proxy-CVD=150
	// minute=12 exchange-CVD=-212 proxy-CVD=186
	// quantity=610 exchange-label=true proxy-label=true proxy-complete=true
	// migration=retain separate feature identities
}

// ExampleCompute_boundary demonstrates integer-unit admission in a historical import audit.
// The boundary-sized records are deliberately adversarial, not plausible exchange trade sizes.
// Scenario:
//   - A migration imports unsigned quantities from a legacy normalized ledger.
//   - It must distinguish an admissible extra negative endpoint from a corrupt positive quantity.
//   - No clamping, rescaling or compensating trade may repair an unrepresentable required prefix.
//
// Process:
//   - Verify exact Sell admission, reject the opposite Buy and reject a compensated overflow.
//   - Route rejected batches to upstream unit/schema reconciliation using sentinel identity.
//
// Complexity:
//   - O(n) time and O(n) output for each independent audit batch.
func ExampleCompute_boundary() {
	const edge = uint64(1) << 63
	ctx := context.Background()
	cases := []struct {
		name   string
		trades []cvd.Trade
		reset  []bool
	}{
		{"signed-endpoint", []cvd.Trade{{Side: cvd.Sell, Volume: edge}, {Side: cvd.Buy, Volume: math.MaxInt64}, {Side: cvd.Buy, Volume: 1}}, []bool{true, false, false}},
		{"positive-out-of-range", []cvd.Trade{{Side: cvd.Buy, Volume: edge}}, []bool{true}},
		{"compensated-prefix", []cvd.Trade{{Side: cvd.Buy, Volume: math.MaxInt64}, {Side: cvd.Buy, Volume: 1}, {Side: cvd.Sell, Volume: 1}}, []bool{true, false, false}},
	}
	for _, batch := range cases {
		result, err := cvd.ComputeStrict(ctx, batch.trades, batch.reset, cvd.ExchangeAggressor)
		if errors.Is(err, cvd.ErrOverflow) {
			fmt.Printf("%s: quarantine overflow=%t nil-result=%t\n", batch.name, true, result.IsNil())
			continue
		}
		if err != nil {
			fmt.Println("unexpected audit error:", err)
			return
		}
		fmt.Printf("%s: first=%d final=%d complete=%t\n", batch.name,
			result.Cumulative[0], result.Cumulative[len(batch.trades)-1], result.Complete[len(batch.trades)-1])
	}

	// Output:
	// signed-endpoint: first=-9223372036854775808 final=0 complete=true
	// positive-out-of-range: quarantine overflow=true nil-result=true
	// compensated-prefix: quarantine overflow=true nil-result=true
}
