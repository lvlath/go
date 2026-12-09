// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn_test demonstrates completed-close surveillance and restartable research pipelines.
// All prices below are engineered, market-scale fixtures, not claimed historical observations.
package doubleturn_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

// ExampleDetectResult_equityDailySurveillance demonstrates an end-of-session reversal scanner.
//
// Scenario:
//   - An equity surveillance service processes 27 completed daily sessions in USD/share.
//   - A failed retest of the prior high is only a candidate until a close strictly below support.
//   - A five-session right shoulder delays publication of the geometry; it cannot be backdated.
//
// Process:
//   - Use explicit five/five shoulders, 1.5% symmetry and 8% minimum neckline depth.
//   - Run the canonical two-kind detector and publish a risk-review observation at BreakAt.
//   - Report the original extrema, actual confirmation and breakout close; do not assume a fill.
//
// Complexity: O(n+e) time and O(min(W,n)+e) space; these are session indices, not elapsed dates.
func ExampleDetectResult_equityDailySurveillance() {
	// Engineered daily closes: two rally peaks with a deep intervening correction.
	closes := []float64{93, 94, 95, 97, 99, 102, 105, 103, 100, 98, 96, 94, 92, 93, 95, 98, 100, 102, 104, 102, 100, 98, 96, 94, 92, 91, 90}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 5, Right: 5}, MinSeparation: 8, MaxSeparation: 20, MaxWait: 4, Tolerance: .015, MinDepth: .08}
	result, err := doubleturn.DetectResult(context.Background(), closes, nil, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// A risk-review record is available only at the confirming close, not at either high.
	for _, e := range result.Events {
		fmt.Printf("equity kind=%d peaks=%d/%d neck=%.2f known=%d break=%d close=%.2f\n", e.Candidate.Kind, e.Candidate.A.Index, e.Candidate.C.Index, e.Candidate.B.Value, e.GeometryKnownAt, e.BreakAt, e.BreakClose)
	}
	// Output:
	// equity kind=1 peaks=6/18 neck=92.00 known=23 break=25 close=91.00
}

// ExampleStream_Push_cryptoMinuteMonitor demonstrates a bounded live completed-minute monitor.
//
// Scenario:
//   - A BTC/USD market-data consumer observes a selloff, a recovery and a second shallow retest.
//   - Two right-shoulder closes confirm the second low. A later resistance touch is not a crossing.
//   - An event is forwarded to research/alert infrastructure at the first eligible closed minute.
//
// Process:
//   - Construct one stream per instrument and resolution.
//   - Push each completed minute once, inspect ok, and forward only confirmed events.
//   - Report elapsed confirmation-to-break delay in observation counts, not network latency.
//
// Complexity: amortized O(1) per minute, O(W) retained window and O(1) outer state.
func ExampleStream_Push_cryptoMinuteMonitor() {
	closes := []float64{67200, 67000, 66600, 66300, 66000, 66200, 66500, 67000, 67500, 67200, 66900, 66400, 66100, 66400, 66800, 67100, 67500, 67700, 67900}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 2, Right: 2}, MinSeparation: 6, MaxSeparation: 12, MaxWait: 5, Tolerance: .005, MinDepth: .015}
	stream, err := doubleturn.New(opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// The service accepts the close only after the upstream candle is final.
	for _, price := range closes {
		event, ok, err := stream.Push(price, true)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ok {
			fmt.Printf("crypto kind=%d known=%d break=%d delay=%d resistance=%.0f close=%.0f\n", event.Candidate.Kind, event.GeometryKnownAt, event.BreakAt, event.BreakAt-event.GeometryKnownAt, event.Candidate.B.Value, event.BreakClose)
		}
	}
	// Output:
	// crypto kind=2 known=14 break=17 delay=3 resistance=67500 close=67700
}

// ExampleDetectTops_touchAndExpiry demonstrates suppression of a stale support-test alert.
//
// Scenario:
//   - An equity alerting system sees an eligible geometric double top but support holds.
//   - The price touches the neckline, rebounds, and only breaks it after the configured horizon.
//   - Sending an alert on the first touch or after expiry would change the decision contract.
//
// Process:
//   - Run the exact same detector with short and extended waiting horizons.
//   - Compare the two resulting ledgers, holding every other policy field fixed.
//   - Treat different horizons as distinct experiment configurations, not adaptive look-ahead.
func ExampleDetectTops_touchAndExpiry() {
	closes := []float64{93, 94, 95, 97, 99, 102, 105, 103, 100, 98, 96, 94, 92, 93, 95, 98, 100, 102, 104, 102, 100, 98, 96, 94, 92, 94, 93, 92, 91}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 5, Right: 5}, MinSeparation: 8, MaxSeparation: 20, MaxWait: 3, Tolerance: .015, MinDepth: .08}
	// The production alert policy admits three subsequent sessions, including the touch.
	short, err := doubleturn.DetectTops(context.Background(), closes, nil, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// An independent research variant allows five subsequent sessions.
	opts.MaxWait = 5
	extended, err := doubleturn.DetectTops(context.Background(), closes, nil, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("three-session alerts=%d five-session alerts=%d\n", len(short), len(extended))
	for _, e := range extended {
		fmt.Printf("delayed strict break=%d close=%.2f age=%d\n", e.BreakAt, e.BreakClose, e.BreakAt-e.GeometryKnownAt)
	}
	// Output:
	// three-session alerts=0 five-session alerts=1
	// delayed strict break=28 close=91.00 age=5
}

// ExampleStream_Restore_energyFeedRecovery demonstrates checkpointed commodity surveillance.
//
// Scenario:
//   - An energy futures feed is interrupted while a confirmed top awaits a support break.
//   - A durable checkpoint preserves the active geometry and last valid close, including a touch.
//   - The restarted process consumes only the subsequent original observations; a real missing
//     quote is submitted with valid=false and cannot connect two independent valid segments.
//
// Process:
//   - Process the first chunk and serialize the detached checkpoint.
//   - Restore into a fresh stream with identical explicit policy and resume at PivotState.Next.
//   - Publish the next confirmed crossing once; external storage owns event-offset deduplication.
func ExampleStream_Restore_energyFeedRecovery() {
	// Engineered USD/barrel closes; NaN is an absent quote, not a numeric input.
	closes := []float64{72.1, 73, 74, 70, 69, 71, 74.1, 72, 70, 69, 68, math.NaN(), 70, 71, 72, 71, 70}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 1, Right: 1}, MinSeparation: 3, MaxSeparation: 8, MaxWait: 4, Tolerance: .005, MinDepth: .05}
	stream, err := doubleturn.New(opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, price := range closes[:10] {
		_, ok, err := stream.Push(price, true)
		if err != nil || ok {
			fmt.Println("unexpected prefix event or error:", err)
			return
		}
	}
	checkpoint, err := json.Marshal(stream.Snapshot())
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var state doubleturn.State
	if err = json.Unmarshal(checkpoint, &state); err != nil {
		fmt.Println("error:", err)
		return
	}
	resumed, err := doubleturn.New(opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if err = resumed.Restore(state); err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("restart next=%d active=%t previous=%.2f\n", state.PivotState.Next, state.Active != nil, state.PrevClose)
	// Input position is restored, not inferred from the number of prior published events.
	for _, price := range closes[state.PivotState.Next:] {
		event, ok, err := resumed.Push(price, !math.IsNaN(price))
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ok {
			fmt.Printf("energy break=%d neck=%.2f close=%.2f\n", event.BreakAt, event.Candidate.B.Value, event.BreakClose)
		}
	}
	fmt.Printf("end next=%d\n", resumed.Snapshot().PivotState.Next)
	// Output:
	// restart next=10 active=true previous=69.00
	// energy break=10 neck=69.00 close=68.00
	// end next=17
}

// ExampleDetectBottoms_directionalResearchLedger demonstrates a masked historical feature pipeline.
//
// Scenario:
//   - A research desk audits a single normalized instrument series containing two distinct valid runs.
//   - The first run contains a top; the second contains a bottom after a data-quality outage.
//   - A downstream model consumes upward reversal observations only, but the detector still evaluates
//     both candidate types to preserve the versioned replacement policy.
//
// Process:
//   - Preserve original coordinates using an explicit validity mask at the missing observation.
//   - Compare the canonical two-kind ledger with the Bottom projection.
//   - Publish only the eligible upward feature index, retaining the original breakout price.
func ExampleDetectBottoms_directionalResearchLedger() {
	closes := []float64{99, 101, 104, 110, 100, 96, 104, 109.4, 102, 96, 95, math.NaN(), 100, 99, 96, 104, 96.3, 100, 104, 105}
	valid := make([]bool, len(closes))
	for i := range valid {
		valid[i] = i != 11
	}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 1, Right: 1}, MinSeparation: 2, MaxSeparation: 8, MaxWait: 4, Tolerance: .01, MinDepth: .05}
	ctx := context.Background()
	all, err := doubleturn.DetectResult(ctx, closes, valid, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	bottoms, err := doubleturn.DetectBottoms(ctx, closes, valid, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("canonical=%d upward=%d missing=11\n", len(all.Events), len(bottoms))
	for _, e := range bottoms {
		fmt.Printf("feature row=%d geometry=%d close=%.2f\n", e.BreakAt, e.GeometryKnownAt, e.BreakClose)
	}
	// Output:
	// canonical=2 upward=1 missing=11
	// feature row=19 geometry=17 close=105.00
}
