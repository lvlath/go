// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots_test demonstrates causal market and industrial telemetry workflows.
// Fixtures are engineered, in stated physical units; none represent audited exchange or plant data.
// AI-Hint: a historical event location is never its release time. Keep the original grid.

package pivots_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/lvlath/go/timeseries/pivots"
)

// ExampleDetectResult_intradaySwings builds retracement references from confirmed closes.
// A research dashboard needs the geometry of completed swings without backdating a feature.
//
// Scenario:
//   - An engineered BTC/USD-like five-minute closing-price series contains two recoveries.
//   - Five historical bars and two following bars establish a strict local extremum.
//   - Each bar's timestamp denotes its close; there is no intrabar or fill inference.
//   - A completed trough-to-peak upswing exposes 38.2%, 50%, and 61.8% retracements.
//
// Process:
//   - Detect the full archive once, then replay decision indices in ascending order.
//   - Admit each event only at KnownAt; keep the latest confirmed trough.
//   - Publish a reference range only when the subsequent higher peak has been confirmed.
//
// Use case:
//   - A charting or feature service can annotate the original turning bar while exposing
//     the derived range to its decision pipeline only at the right-shoulder close.
//
// Complexity: O(n+e) detection and causal replay, O(min(W,n)+e) auxiliary/output storage.
func ExampleDetectResult_intradaySwings() {
	const (
		barInterval = 5 * time.Minute
		leftBars    = 5
		rightBars   = 2
		fib382      = 0.382
		fib500      = 0.500
		fib618      = 0.618
	)
	// Engineered USD prices, in one instrument's original chronological close grid.
	prices := []float64{
		67420, 67470, 67510, 67580, 67620, 67840, 67790, 67650,
		67560, 67490, 67280, 67360, 67480, 67590, 67720, 68040,
		67970, 67860, 67770, 67650, 67510, 67580, 67720, 67830,
		68000, 68130, 68040, 67920,
	}
	firstClose := time.Date(2026, time.November, 24, 9, 0, 0, 0, time.UTC)
	opts := pivots.Options{Left: leftBars, Right: rightBars}
	result, err := pivots.DetectResult(context.Background(), prices, nil, opts)
	if err != nil {
		fmt.Println("detect:", err)
		return
	}

	// The event cursor is chronological by KnownAt, not by a chart annotation's Index.
	cursor := 0
	var trough pivots.Event
	for decision := range prices {
		for cursor < len(result.Events) && result.Events[cursor].KnownAt <= int64(decision) {
			event := result.Events[cursor]
			cursor++
			origin := firstClose.Add(time.Duration(event.Index) * barInterval)
			available := firstClose.Add(time.Duration(event.KnownAt) * barInterval)
			if event.Kind == pivots.Trough {
				trough = event // Keep an already confirmed low, never a future one.
				fmt.Printf("trough %s known %s USD %.0f\n", origin.Format("15:04"), available.Format("15:04"), event.Value)
				continue
			}
			fmt.Printf("peak   %s known %s USD %.0f\n", origin.Format("15:04"), available.Format("15:04"), event.Value)
			// A positive, chronological upswing is an application rule, not part of pivots.
			if trough.Kind == pivots.Trough && trough.Index < event.Index && trough.Value < event.Value {
				rangeUSD := event.Value - trough.Value
				fmt.Printf("  available %s range %.0f retracements %.2f / %.2f / %.2f\n",
					available.Format("15:04"), rangeUSD, event.Value-fib382*rangeUSD,
					event.Value-fib500*rangeUSD, event.Value-fib618*rangeUSD)
				trough = pivots.Event{} // Consume this completed pair exactly once in the replay.
			}
		}
	}
	// Output:
	// peak   09:25 known 09:35 USD 67840
	// trough 09:50 known 10:00 USD 67280
	// peak   10:15 known 10:25 USD 68040
	//   available 10:25 range 760 retracements 67749.68 / 67660.00 / 67570.32
	// trough 10:40 known 10:50 USD 67510
	// peak   11:05 known 11:15 USD 68130
	//   available 11:15 range 620 retracements 67893.16 / 67820.00 / 67746.84
}

// ExampleStream_Push_tickReplay monitors confirmed turns in an ordered quote feed.
// It demonstrates a bounded-latency information contract, not a hard real-time SLA.
//
// Scenario:
//   - A market-data service receives USD bid/ask snapshots with consecutive sequence IDs.
//   - A missing sequence and a crossed quote are not valid midpoint observations.
//   - Two observations on either side define a strict swing in the admitted midpoint.
//   - A feed-quality gap must end the valid run while preserving the original sequence grid.
//
// Process:
//   - Construct an independent symmetric stream and submit every sequence position.
//   - Admit only positive, noncrossed quotes; submit false for unavailable positions.
//   - Publish confirmed evidence with both exchange-sequence coordinates.
//
// Complexity: O(n) amortized total time and O(W) state; individual Push is not hard O(1).
func ExampleStream_Push_tickReplay() {
	const (
		firstSequence int64 = 84000
		shoulder      int   = 2
	)
	type quote struct {
		bid, ask float64 // USD per unit; zero pair denotes an unavailable snapshot in this fixture.
	}
	quotes := []quote{
		{100.00, 100.02}, {100.02, 100.04}, {100.04, 100.06},
		{100.03, 100.05}, {100.01, 100.03}, {99.98, 100.00},
		{99.96, 99.98}, {99.97, 99.99}, {99.99, 100.01},
		{100.02, 100.04}, {}, {100.20, 100.18}, // Missing snapshot, then crossed quote.
		{100.10, 100.12}, {100.12, 100.14}, {100.15, 100.17},
		{100.13, 100.15}, {100.11, 100.13}, {100.07, 100.09},
		{100.05, 100.07}, {100.08, 100.10}, {100.10, 100.12},
	}
	stream, err := pivots.NewSymmetric(shoulder)
	if err != nil {
		fmt.Println("new:", err)
		return
	}

	for offset, q := range quotes {
		// The caller owns source validation. Never infer a missing sequence from price alone.
		valid := q.bid > 0 && q.ask >= q.bid && !math.IsInf(q.bid, 0) && !math.IsInf(q.ask, 0)
		mid := math.NaN() // Masked numeric payloads are intentionally ignored by the detector.
		if valid {
			mid = q.bid/2 + q.ask/2 // Avoid summing two full-size positive prices first.
		} else {
			fmt.Printf("sequence %d unavailable; restart warm-up\n", firstSequence+int64(offset))
		}
		event, ok, err := stream.Push(mid, valid)
		if err != nil {
			fmt.Println("push:", err)
			return
		}
		if ok {
			kind := "peak"
			if event.Kind == pivots.Trough {
				kind = "trough"
			}
			fmt.Printf("%s origin=%d release=%d midpoint=%.2f\n",
				kind, firstSequence+event.Index, firstSequence+event.KnownAt, event.Value)
		}
	}
	// Output:
	// peak origin=84002 release=84004 midpoint=100.05
	// trough origin=84006 release=84008 midpoint=99.97
	// sequence 84010 unavailable; restart warm-up
	// sequence 84011 unavailable; restart warm-up
	// peak origin=84014 release=84016 midpoint=100.16
	// trough origin=84018 release=84020 midpoint=100.06
}

// ExampleDetectPeaks_weekendMask derives separate resistance and support witnesses
// on an explicitly masked hourly grid spanning an engineered FX weekend closure.
//
// Scenario:
//   - A reconciliation service keeps the same hourly UTC grid across a scheduled closure.
//   - High and low quotes are separate scalar observations in USD per EUR.
//   - The venue/calendar adapter, not pivots, supplies unavailable positions.
//   - A sharp reopening price discontinuity must not create a cross-weekend extremum.
//
// Process:
//   - Populate only admitted high/low rows; keep all closed-hour positions masked.
//   - Select high-series peaks and low-series troughs through independent projections.
//   - Replay by KnownAt; do not pair events by their positions in the returned slices.
//
// Complexity: two O(n+e) detections and one O(n+e) join; each series owns its event ledger.
func ExampleDetectPeaks_weekendMask() {
	const (
		interval = time.Hour
		shoulder = 2
	)
	type bar struct{ high, low float64 }
	friday := []bar{{1.0845, 1.0837}, {1.0853, 1.0841}, {1.0868, 1.0851}, {1.0860, 1.0848}, {1.0852, 1.0840}}
	reopened := []bar{
		{1.0800, 1.0790}, {1.0805, 1.0798}, {1.0816, 1.0804}, {1.0811, 1.0800},
		{1.0800, 1.0790}, {1.0793, 1.0783}, {1.0797, 1.0787}, {1.0807, 1.0799},
		{1.0815, 1.0804}, {1.0810, 1.0801}, {1.0803, 1.0793}, {1.0806, 1.0798},
	}
	start := time.Date(2026, time.November, 27, 17, 0, 0, 0, time.UTC)
	reopen := time.Date(2026, time.November, 29, 22, 0, 0, 0, time.UTC)
	reopenIndex := int(reopen.Sub(start) / interval) // The caller's explicitly admitted grid.
	n := reopenIndex + len(reopened)
	high, low, valid := make([]float64, n), make([]float64, n), make([]bool, n)
	for i := range high {
		high[i], low[i] = math.NaN(), math.NaN() // Preserve every unavailable hour.
	}
	for i, b := range friday {
		high[i], low[i], valid[i] = b.high, b.low, true
	}
	for i, b := range reopened {
		j := reopenIndex + i
		high[j], low[j], valid[j] = b.high, b.low, true
	}

	opts := pivots.Options{Left: shoulder, Right: shoulder}
	ctx := context.Background()
	resistance, err := pivots.DetectPeaks(ctx, high, valid, opts)
	if err != nil {
		fmt.Println("high:", err)
		return
	}
	support, err := pivots.DetectTroughs(ctx, low, valid, opts)
	if err != nil {
		fmt.Println("low:", err)
		return
	}
	fmt.Printf("unavailable hours=%d; first post-reopen possible release=%s\n",
		reopenIndex-len(friday), reopen.Add(2*shoulder*interval).Format("Mon 15:04"))
	// Merge by the original decision grid; two different series may confirm on one bar.
	p, q := 0, 0
	for j := 0; j < n; j++ {
		if p < len(resistance) && resistance[p].KnownAt == int64(j) {
			e := resistance[p]
			fmt.Printf("resistance %.4f origin=%s known=%s\n", e.Value,
				start.Add(time.Duration(e.Index)*interval).Format("Mon 15:04"), start.Add(time.Duration(j)*interval).Format("Mon 15:04"))
			p++
		}
		if q < len(support) && support[q].KnownAt == int64(j) {
			e := support[q]
			fmt.Printf("support    %.4f origin=%s known=%s\n", e.Value,
				start.Add(time.Duration(e.Index)*interval).Format("Mon 15:04"), start.Add(time.Duration(j)*interval).Format("Mon 15:04"))
			q++
		}
	}
	// Output:
	// unavailable hours=48; first post-reopen possible release=Mon 02:00
	// resistance 1.0868 origin=Fri 19:00 known=Fri 21:00
	// resistance 1.0816 origin=Mon 00:00 known=Mon 02:00
	// support    1.0783 origin=Mon 03:00 known=Mon 05:00
	// resistance 1.0815 origin=Mon 06:00 known=Mon 08:00
}

// ExampleStream_Restore_serviceRestart recovers a vibration-monitoring feature worker.
// Its numeric continuation is serialized with application-owned source and ledger metadata.
//
// Scenario:
//   - A wind-turbine monitor receives engineered one-minute RMS vibration values in mm/s.
//   - The process restarts during the right shoulder of an unconfirmed peak.
//   - A checkpoint must restore the comparison state at the same absolute position.
//   - Previously published events remain in an external ledger; the detector never re-emits them.
//
// Process:
//   - Process a prefix, persist detached State and the last emitted KnownAt in an envelope.
//   - Serialize through JSON, check the source identity and restore an independent stream.
//   - Continue at Next and compare the reconstructed ledger to a complete batch.
//
// Notes:
//   - This is a numeric replay demonstration, not an exactly-once storage protocol.
//   - A durable service must commit checkpoint, input offset and output ledger atomically
//     or deduplicate using authenticated source identity and confirmation coordinates.
//
// Complexity: O(n+e) replay and batch verification, O(W) snapshot/rebuild, O(e) ledger.
func ExampleStream_Restore_serviceRestart() {
	const (
		source = "turbine-07/gearbox-rms-mm-s"
		cut    = 13
	)
	values := []float64{2.1, 2.3, 3.2, 2.8, 2.5, 2.2, 1.9, 2.1, 2.4, 2.7, 3.1, 4.5, 3.8, 3.3, 2.9, 2.4, 2.0, 2.2, 2.6, 3.4, 3.0, 2.7}
	opts := pivots.Options{Left: 2, Right: 2}
	a, err := pivots.New(opts)
	if err != nil {
		fmt.Println("new:", err)
		return
	}
	type checkpoint struct {
		Source        string
		LastPublished int64
		Detector      pivots.State
	}
	ledger := make([]pivots.Event, 0)
	lastPublished := int64(-1) // A caller-owned offset, separate from the numeric tail.
	for _, value := range values[:cut] {
		event, ok, err := a.Push(value, true)
		if err != nil {
			fmt.Println("prefix:", err)
			return
		}
		if ok {
			ledger = append(ledger, event)
			lastPublished = event.KnownAt
		}
	}
	encoded, err := json.Marshal(checkpoint{Source: source, LastPublished: lastPublished, Detector: a.Snapshot()})
	if err != nil {
		fmt.Println("encode:", err)
		return
	}
	var saved checkpoint
	if err := json.Unmarshal(encoded, &saved); err != nil {
		fmt.Println("decode:", err)
		return
	}
	if saved.Source != source || saved.Detector.Next != cut || saved.LastPublished < -1 || saved.LastPublished >= saved.Detector.Next {
		fmt.Println("incompatible checkpoint")
		return
	}
	b, err := pivots.New(opts)
	if err != nil {
		fmt.Println("new:", err)
		return
	}
	if err := b.Restore(saved.Detector); err != nil {
		fmt.Println("restore:", err)
		return
	}
	fmt.Printf("checkpoint next=%d tail=%d last-confirmed=%d\n", saved.Detector.Next, len(saved.Detector.Tail), saved.LastPublished)
	lastPublished = saved.LastPublished // Restore the separately persisted application ledger offset.
	for _, value := range values[saved.Detector.Next:] {
		event, ok, err := b.Push(value, true)
		if err != nil {
			fmt.Println("resume:", err)
			return
		}
		if ok {
			if event.KnownAt <= lastPublished {
				fmt.Println("duplicate or reordered confirmation")
				return
			}
			ledger = append(ledger, event)
			lastPublished = event.KnownAt
			fmt.Printf("resumed origin=%d known=%d RMS=%.1f mm/s\n", event.Index, event.KnownAt, event.Value)
		}
	}
	batch, err := pivots.Detect(context.Background(), values, nil, opts)
	if err != nil {
		fmt.Println("batch:", err)
		return
	}
	fmt.Printf("ledger=%d batch-parity=%t next=%d\n", len(ledger), slices.Equal(ledger, batch), b.Snapshot().Next)
	// Output:
	// checkpoint next=13 tail=4 last-confirmed=8
	// resumed origin=11 known=13 RMS=4.5 mm/s
	// resumed origin=16 known=18 RMS=2.0 mm/s
	// resumed origin=19 known=21 RMS=3.4 mm/s
	// ledger=5 batch-parity=true next=22
}

// ExampleDetectSymmetric_telemetryPlateau separates strict turning evidence from
// a threshold policy in a quantized differential-pressure residual monitor.
//
// Scenario:
//   - A data-center cooling loop logs signed pressure residuals in kPa.
//   - Quantized repeated readings can create a flat high/low plateau, not a strict pivot.
//   - A genuine zero residual can be a strict peak surrounded by negative readings.
//   - An operations dashboard highlights strict turning points beyond a configured magnitude;
//     persistent threshold exceedance belongs to a separate level alarm.
//
// Process:
//   - Use the explicit symmetric facade with a one-observation shoulder.
//   - Preserve all confirmed zero and nonzero extrema; classify them in caller code.
//   - Compare the total threshold exceedances with strict turning-point review candidates.
//
// Complexity: O(n+e) time, O(min(W,n)+e) space; no epsilon or smoothing.
func ExampleDetectSymmetric_telemetryPlateau() {
	const (
		shoulder    = 1
		reviewLimit = 1.0 // Example application threshold in kPa, not a detector option.
	)
	residual := []float64{-0.4, 0, -0.4, 0.8, 1.4, 1.4, 1.4, 0.6, -0.2, -1.6, -0.7, -0.2,
		0.5, 1.2, 0.3, -0.1, -0.8, -0.8, -0.2, 0.2, 0.6, 0.6, 0.1, -1.2, -0.3}
	result, err := pivots.DetectSymmetric(context.Background(), residual, nil, shoulder)
	if err != nil {
		fmt.Println("detect:", err)
		return
	}
	turns, zeroTurns, exceeded := 0, 0, 0
	for _, value := range residual {
		if math.Abs(value) >= reviewLimit {
			exceeded++ // A plateau can still violate a level policy without being a pivot.
		}
	}
	for _, event := range result.Events {
		if event.Value == 0 {
			zeroTurns++
			fmt.Printf("defined zero turn at %d known=%d\n", event.Index, event.KnownAt)
		}
		if math.Abs(event.Value) >= reviewLimit {
			turns++
			fmt.Printf("review origin=%d known=%d residual=%+.1f kPa\n", event.Index, event.KnownAt, event.Value)
		}
	}
	fmt.Printf("level exceedances=%d strict reviews=%d zero turns=%d\n", exceeded, turns, zeroTurns)
	// Output:
	// defined zero turn at 1 known=2
	// review origin=9 known=10 residual=-1.6 kPa
	// review origin=13 known=14 residual=+1.2 kPa
	// review origin=23 known=24 residual=-1.2 kPa
	// level exceedances=6 strict reviews=3 zero turns=1
}
