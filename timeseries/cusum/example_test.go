// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test demonstrates causal monitoring, operational recovery, and safe replay.
// All fixtures are deterministic engineering scenarios, not historical or live data claims.

package cusum_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/lvlath/go/timeseries/cusum"
)

// ExampleStream_Push_cryptoRegime demonstrates online monitoring of XRP/USDT returns.
// A risk service consumes completed five-minute bars and escalates sustained changes
// rather than treating one volatile candle or a threshold crossing as a trading instruction.
//
// Scenario:
//   - The baseline comes from a previously closed calibration window: Center=0 bps,
//     Scale=10 bps. The fixture models consolidation, upward repricing, and a reversal.
//   - Each observation is the log return between consecutive completed closes, not a price level.
//   - Every event carries the current bar's close time and the normalized pre-reset score.
//
// Process:
//   - Construct one frozen detector for this market and bar interval.
//   - Convert each newly closed pair into a basis-point log return and Push it once.
//   - Send the event to a regime-review queue; do not backdate it or infer institutional activity.
//
// Complexity:
//   - O(n) work for n closes, O(1) live detector state; no retained candle history in CUSUM.
//
// AI-Hints:
//   - Never recompute Scale from the monitored suffix or feed an unfinished bar.
//   - A production strategy must independently validate false-alarm rate, latency, and execution risk.
func ExampleStream_Push_cryptoRegime() {
	// Engineered closed prices in USDT, with realistic XRP-scale increments.
	closes := []float64{
		0.59000, 0.59012, 0.58994, 0.59006, 0.59000, 0.59018, 0.59005,
		0.59123, 0.59271, 0.59420, 0.59442, 0.59417, 0.59435,
		0.59316, 0.59168, 0.59020, 0.59003, 0.59021, 0.59008,
		0.59027, 0.59015, 0.59032, 0.59022, 0.59034, 0.59028,
	}
	const bpsPerLogUnit = 10_000
	const barInterval = 5 * time.Minute
	firstClose := time.Date(2026, 1, 15, 9, 0, 0, 0, time.UTC) // Synthetic timestamp grid.
	stream, err := cusum.New(cusum.Options{Center: 0, Scale: 10, Allowance: .5, Threshold: 4})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Return index zero belongs to the second close; the initial price is only an anchor.
	for i := 1; i < len(closes); i++ {
		ret := bpsPerLogUnit * math.Log(closes[i]/closes[i-1]) // Use two already closed bars.
		event, ok, err := stream.Push(ret, true)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ok {
			closedAt := firstClose.Add(time.Duration(i) * barInterval) // Join to availability time, not onset.
			fmt.Printf("XRP/USDT %s UTC slot=%d side=%+d score=%.2f review=regime\n",
				closedAt.Format("15:04"), event.Index, event.Side, event.Score)
		}
	}
	fmt.Printf("closed returns=%d next=%d\n", len(closes)-1, stream.Snapshot().Next)

	// Output:
	// XRP/USDT 09:45 UTC slot=8 side=+1 score=5.51 review=regime
	// XRP/USDT 10:15 UTC slot=14 side=-1 score=5.51 review=regime
	// closed returns=24 next=24
}

// ExampleAnalyze_forecastDegradation demonstrates delayed-label monitoring for ML load forecasts.
// A grid operator can investigate a forecasting model when matured prediction errors drift away
// from the frozen calibration baseline, before automatically replacing the model.
//
// Scenario:
//   - Forecasts predict demand in MW three 15-minute slots ahead. Labels become available
//     at their target slot in this fixture; a missing measurement is explicitly masked.
//   - The first three publication slots have no matured forecast, and the missing target
//     is not scored. Later errors rise during an engineered demand regime change.
//   - Center=2 MW and Scale=2 MW come from a separate prior calibration artifact.
//
// Process:
//   - Align each prediction with its own matured actual value on the publication grid.
//   - Compute the absolute errors only for available forecast/target pairs.
//   - Analyze the aligned sequence and report the original issue slot and detection slot.
//
// Complexity:
//   - O(n) preparation and scan, O(n) aligned input plus O(e) result events.
//
// AI-Hints:
//   - Absolute error is not signed residual; Up denotes worsening error relative to baseline.
//   - A mean-error shift is a diagnostic, not proof of concept drift or of model superiority.
func ExampleAnalyze_forecastDegradation() {
	const horizon = 3
	// Each entry is one issued forecast paired with its target, not the contemporaneous load.
	forecasts := []float64{104, 105, 107, 110, 112, 114, 117, 120, 122, 123, 124, 126, 128, 130, 130, 129, 127, 125, 123, 120, 118, 116}
	actual := []float64{106, 104, 109, 112, 111, 116, 119, 127, 131, 132, 134, 136, 137, 138, 133, 131, 128, 126, 125, 121, 120, 117}
	const missingIssue = 12 // No target measurement for this forecast; the publication slot remains occupied.
	loss := make([]float64, len(forecasts)+horizon)
	valid := make([]bool, len(loss))
	for issue, prediction := range forecasts {
		available := issue + horizon // Only now is this forecast-target pair eligible for scoring.
		if issue == missingIssue {
			loss[available] = math.NaN() // Payload is immaterial when the mask is false.
			continue
		}
		loss[available] = math.Abs(actual[issue] - prediction)
		valid[available] = true
	}
	result, err := cusum.Analyze(context.Background(), loss, valid,
		cusum.Options{Center: 2, Scale: 2, Allowance: .5, Threshold: 4})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, event := range result.Events {
		fmt.Printf("label slot=%d issue=%d error=%.0f MW side=%+d score=%.1f\n",
			event.Index, event.Index-horizon, loss[event.Index], event.Side, event.Score)
	}
	fmt.Printf("publication slots=%d scored=%d final-next=%d\n", len(loss), len(forecasts)-1, result.Final.Next)

	// Output:
	// label slot=11 issue=8 error=9 MW side=+1 score=5.0
	// label slot=13 issue=10 error=10 MW side=+1 score=6.5
	// publication slots=25 scored=21 final-next=25
}

// ExampleDetect_sessionGap demonstrates gap-aware monitoring of exchange-market microstructure.
// A futures risk pipeline monitors normalized intraday midquote changes without combining
// cumulative evidence across clearing pauses or feed outages.
//
// Scenario:
//   - Upstream has already standardized within-session returns using a frozen baseline.
//   - The opening anchor and unavailable feed intervals are invalid observations, not zeros.
//   - Two near-threshold upward runs separated by a gap must not combine into an alarm.
//   - A genuine downward run inside a later session must still be detected.
//
// Process:
//   - Preserve the original slot grid and explicit validity mask.
//   - Use Detect with identity Options and compare to AnalyzeStandardized for the same input.
//   - Map emitted indices back to the original feed slots and expose gap count to monitoring.
//
// Complexity:
//   - O(n) per scan and O(e) event output; no filling, interpolation, or sorting.
//
// AI-Hints:
//   - Do not compact invalid rows, bridge the overnight price return, or mark missing data as zero.
func ExampleDetect_sessionGap() {
	// Values are standardized within-session changes, not raw prices.
	z := []float64{math.NaN(), .5, -.5, 0, 2, 2, math.NaN(), math.Inf(1), 2, 2, 0, -.5,
		0, math.NaN(), -.5, -2, -2.5, -2, 0, .5, 0, math.NaN(), 1, 0}
	valid := []bool{false, true, true, true, true, true, false, false, true, true, true, true,
		true, false, true, true, true, true, true, true, true, false, true, true}
	ctx := context.Background()
	const allowance, threshold = .5, 4
	events, err := cusum.Detect(ctx, z, valid, cusum.Options{Scale: 1, Allowance: allowance, Threshold: threshold})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	structured, err := cusum.AnalyzeStandardized(ctx, z, valid, allowance, threshold)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if !slices.Equal(events, structured.Events) {
		fmt.Println("error: facade disagreement")
		return
	}
	gaps := 0
	for _, admitted := range valid {
		if !admitted {
			gaps++
		}
	}
	for _, event := range events {
		fmt.Printf("futures slot=%d side=%+d score=%.1f\n", event.Index, event.Side, event.Score)
	}
	fmt.Printf("slots=%d gaps=%d alarms=%d final-next=%d\n", len(z), gaps, len(events), structured.Final.Next)

	// Output:
	// futures slot=17 side=-1 score=5.0
	// slots=24 gaps=5 alarms=1 final-next=24
}

// ExampleNewFromState_checkpointReplay demonstrates a restartable industrial monitoring worker.
// A compressor vibration pipeline must preserve accumulated evidence and absolute offsets across
// worker replacement while keeping planned sensor maintenance separate from actual vibration.
//
// Scenario:
//   - The feature is windowed RMS vibration velocity in mm/s, with a fixed 3 mm/s center
//     and 0.5 mm/s reference scale. The first chunk ends with unfinished upward evidence.
//   - A trusted checkpoint binds the numeric snapshot to the sensor and calibration revision.
//   - The second chunk includes maintenance gaps and a later renewed deviation.
//
// Process:
//   - Analyze the first chunk; serialize the exact final numeric state in a source envelope.
//   - Decode the record, verify source and model identity, and construct a resumed detector.
//   - PushBatch the remaining slots and compare against one uninterrupted Analyze call.
//
// Complexity:
//   - O(n) total scan, O(1) checkpoint, O(e) detached events; serialization is caller-owned.
//
// AI-Hints:
//   - JSON float round-trip preserves finite binary64 values in Go; other readers must do likewise.
//   - An actual durable checkpoint needs authenticated provenance and atomic event/offset delivery.
func ExampleNewFromState_checkpointReplay() {
	const source = "compressor-A/vibration-rms"
	const revision = "calibration-17"
	opts := cusum.Options{Center: 3, Scale: .5, Allowance: .5, Threshold: 4}
	x := []float64{3, 3.1, 2.9, 3, 3.2, 3.4, 3.8, 4, 4.1, 4.2, 3.1, 3,
		math.NaN(), math.NaN(), 3.1, 3.3, 3.6, 4, 4.2, 4.1, 3, 2.9, 3.1, 3}
	valid := make([]bool, len(x))
	for i := range valid {
		valid[i] = i != 12 && i != 13 // Explicit planned maintenance slots; not inferred from payload.
	}
	const split = 8
	ctx := context.Background()
	first, err := cusum.Analyze(ctx, x[:split], valid[:split], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	type checkpoint struct {
		Source      string
		Calibration string
		State       cusum.State
	}
	// The envelope contains source/model identity as well as the exact numerical continuation.
	wire, err := json.Marshal(checkpoint{Source: source, Calibration: revision, State: first.Final})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var saved checkpoint
	if err = json.Unmarshal(wire, &saved); err != nil {
		fmt.Println("error:", err)
		return
	}
	if saved.Source != source || saved.Calibration != revision || saved.State.Options != opts {
		fmt.Println("error: incompatible checkpoint identity")
		return
	}
	resumed, err := cusum.NewFromState(saved.State)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("checkpoint next=%d positive=%.2f\n", saved.State.Next, saved.State.Positive)
	second, err := resumed.PushBatch(ctx, x[split:], valid[split:])
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	whole, err := cusum.Analyze(ctx, x, valid, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Clone protects the first artifact when concatenating the newly emitted events.
	joined := append(first.Clone().Events, second.Events...)
	for _, event := range second.Events {
		fmt.Printf("maintenance-monitor slot=%d side=%+d score=%.2f\n", event.Index, event.Side, event.Score)
	}
	fmt.Printf("replay matches=%t next=%d\n", slices.Equal(joined, whole.Events) && second.Final == whole.Final, resumed.Snapshot().Next)

	// Output:
	// checkpoint next=8 positive=2.90
	// maintenance-monitor slot=8 side=+1 score=4.60
	// maintenance-monitor slot=18 side=+1 score=4.20
	// replay matches=true next=24
}

// ExampleStream_PushBatch_latencyRecovery demonstrates transactional telemetry ingestion.
// An SRE worker processes a broker batch of p95 service latency observations. A bad record
// late in a chunk must not advance the durable source offset or publish a partial alert list.
//
// Scenario:
//   - Frozen healthy-service calibration: Center=100 ms, Scale=10 ms, k=.5, h=4.
//   - A traffic increase produces sustained latency degradation; the last record of the
//     first broker delivery is corrupt. Its corrected replacement is available on retry.
//
// Process:
//   - Admit a healthy prefix and save the committed state.
//   - Submit a chunk that would emit an alarm before encountering an invalid payload.
//   - Classify ErrValue, confirm rollback, correct the source record, and retry the entire chunk.
//   - Process a final recovery chunk and publish only successfully committed alarms.
//
// Complexity:
//   - O(n) scan per attempt, O(e+1) workspace/result. Retained stream state stays constant.
//
// AI-Hints:
//   - Retry a failed batch from its original offset; do not skip the bad row or double-count early alarms.
//   - In-memory atomicity is not a distributed transaction with the message broker or alert sink.
func ExampleStream_PushBatch_latencyRecovery() {
	ctx := context.Background()
	stream, err := cusum.New(cusum.Options{Center: 100, Scale: 10, Allowance: .5, Threshold: 4})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	prefix := []float64{99, 102, 98, 100, 103, 101, 110, 115}
	if _, err = stream.PushBatch(ctx, prefix, nil); err != nil {
		fmt.Println("error:", err)
		return
	}
	before := stream.Snapshot()
	chunk := []float64{120, 125, 130, 132, 128, math.NaN()}
	failed, err := stream.PushBatch(ctx, chunk, nil)
	fmt.Printf("rejected=%t no-result=%t rollback=%t offset=%d\n",
		errors.Is(err, cusum.ErrValue), failed.IsNil(), stream.Snapshot() == before, before.Next)
	if !errors.Is(err, cusum.ErrValue) || !failed.IsNil() || stream.Snapshot() != before {
		return
	}
	chunk[len(chunk)-1] = 124 // Replace only the corrected source record before retrying the complete batch.
	accepted, err := stream.PushBatch(ctx, chunk, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, event := range accepted.Events {
		fmt.Printf("latency slot=%d side=%+d score=%.1f\n", event.Index, event.Side, event.Score)
	}
	recovery := []float64{108, 102, 99, 100, 99, 102, 98, 101, 100, 99}
	last, err := stream.PushBatch(ctx, recovery, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("recovery alarms=%d next=%d\n", len(last.Events), last.Final.Next)

	// Output:
	// rejected=true no-result=true rollback=true offset=8
	// latency slot=9 side=+1 score=5.0
	// latency slot=11 side=+1 score=5.2
	// latency slot=13 side=+1 score=4.2
	// recovery alarms=0 next=24
}
