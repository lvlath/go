// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds_test demonstrates complete causal timing workflows.
// Transport data are engineered, reproducible replay traces, not historical captures.
// Each example admits evidence, invokes Estimate and makes a diagnostic decision.
package clockbounds_test

import (
	"context"
	"errors"
	"fmt"
	"math/big"

	"github.com/lvlath/go/timeseries/clockbounds"
)

// ExampleEstimate_industrialTelemetry demonstrates an industrial controller checking
// whether a temperature sensor's remote event is provably fresh at a local decision.
//
// Scenario:
//   - Twelve replay exchanges model an authenticated stable sensor link every 250 ms.
//   - Forward/return/decoder delays are distinct; stamps have a 1 ms quantum.
//   - The adapter certifies one clock pair and a relative drift limit of 100 ppb.
//
// Process:
//   - Estimate offset at 3 s with a 3 s receipt age, 30 ms RTT and eight-probe minimum.
//   - Translate the full remote event bucket, adding the drift allowance for an independently certified 200 ms event-to-decision interval.
//   - Admit the event only if the whole interval is inside a 100 ms freshness window
//     and the event was actually available by the decision cutoff. Compare a fresh reading,
//     a window-straddling reading, a late decoded reading and an inconsistent receipt.
//
// Complexity: O(n) estimation and O(1) scalar event admission, after O(n) fixture preparation.
// AI-Hints: A fresh-looking midpoint cannot replace full interval containment.
func ExampleEstimate_industrialTelemetry() {
	// Deterministic millisecond trace: forward, return, decode.
	rows := transportTrace([]transportSample{
		{4, 8, 2}, {6, 5, 1}, {7, 4, 3}, {3, 7, 2},
		{5, 6, 1}, {8, 4, 2}, {4, 5, 2}, {6, 3, 1},
		{7, 7, 2}, {3, 4, 1}, {5, 3, 2}, {4, 6, 3},
	}, 250, 25)
	const (
		decisionNS = 3000 * nsPerMS
		freshNS    = 100 * nsPerMS
		ratePPB    = 100
		// An independent acquisition trigger bounds the event-to-decision duration by 200 ms.
		// At 100 ppb this contributes 20 ns, independent of the freshness threshold.
		eventDriftNS = 20
	)
	opts := clockbounds.Options{AtNS: decisionNS, MaxAgeNS: decisionNS, MaxRTTNS: 30 * nsPerMS,
		DriftPPB: ratePPB, MinProbes: 8}
	result, err := clockbounds.Estimate(context.Background(), rows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Only a Bounded result is eligible for the subsequent event translation.
	if result.Status != clockbounds.Bounded {
		fmt.Println("sensor evidence unavailable", result.Status)
		return
	}
	fmt.Printf("sensor used=%d offset_ns=[%d,%d] witnesses=%d/%d\n",
		result.Used, result.LowerNS, result.UpperNS, rows[result.LowerIndex].Sequence, rows[result.UpperIndex].Sequence)

	// The events belong to the same authenticated clock as the probe stamps. The last
	// row intentionally contradicts its receipt coordinate and must not be admitted.
	for _, event := range []struct {
		name                             string
		stampMS, receivedMS, availableMS int64
	}{
		{"fresh", 2970, 2955, 2960},
		{"straddles-window", 2925, 2920, 2930},
		{"late-decoder", 2980, 2970, 3001},
		{"inconsistent-receipt", 3010, 2975, 2990},
	} {
		// All coordinates of this fixture are small enough for exact signed subtraction.
		// Real adapters must check representability before narrowing translated endpoints.
		stampNS := event.stampMS * nsPerMS
		localEarliest := stampNS - result.UpperNS - eventDriftNS
		localLatest := stampNS + stampQuantumNS - 1 - result.LowerNS + eventDriftNS
		// Full containment and actual delivery are independent requirements. A midpoint
		// inside the window is not sufficient, and a late decoder cannot backdate a reading.
		ready := fixtureEventReady(localEarliest, localLatest, event.receivedMS*nsPerMS,
			event.availableMS*nsPerMS, decisionNS, decisionNS-freshNS)
		fmt.Printf("event=%s local_ns=[%d,%d] ready=%t\n", event.name, localEarliest, localLatest, ready)
	}

	// Output:
	// sensor used=12 offset_ns=[21999950,29000074] witnesses=11/10
	// event=fresh local_ns=[2940999906,2949000069] ready=true
	// event=straddles-window local_ns=[2895999906,2904000069] ready=false
	// event=late-decoder local_ns=[2950999906,2959000069] ready=false
	// event=inconsistent-receipt local_ns=[2980999906,2989000069] ready=false
}

// ExampleEstimate_asymmetricRoutes demonstrates a latency monitor with two routes
// whose one-way queueing biases point corrections in opposite directions.
//
// Scenario:
//   - Six requests traverse a congested uplink, six a congested downlink.
//   - An independently stable laboratory source permits an explicit zero-drift policy.
//   - The operator needs an offset uncertainty width below 10 ms, not a point guess.
//
// Process:
//   - Estimate each route cohort using identical decision coordinates.
//   - Combine both admitted cohorts without reordering, preserving source witnesses.
//   - Use the full combined width to decide whether more timing evidence is needed.
//
// Complexity: O(n) across the three calls, O(1) kernel workspace per call.
// AI-Hints: Transport asymmetry is permitted; mixing unrelated remote clocks is not.
func ExampleEstimate_asymmetricRoutes() {
	rows := transportTrace([]transportSample{
		{35, 2, 1}, {40, 4, 2}, {32, 3, 1}, {45, 2, 3}, {38, 5, 2}, {36, 3, 2},
		{3, 40, 1}, {4, 35, 2}, {2, 45, 1}, {5, 32, 3}, {3, 38, 2}, {2, 42, 1},
	}, 100, 40)
	opts := clockbounds.Options{AtNS: 1300 * nsPerMS, MaxAgeNS: 1300 * nsPerMS,
		MaxRTTNS: 100 * nsPerMS, DriftPPB: 0, MinProbes: 6}
	ctx := context.Background()
	uplink, err := clockbounds.Estimate(ctx, rows[:6], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	downlink, err := clockbounds.Estimate(ctx, rows[6:], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	opts.MinProbes = 12 // The combined diagnostic policy requires both complete cohorts.
	combined, err := clockbounds.Estimate(ctx, rows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// The fixture requires both route cohorts and their intersection to be bounded.
	if uplink.Status != clockbounds.Bounded || downlink.Status != clockbounds.Bounded || combined.Status != clockbounds.Bounded {
		fmt.Println("route evidence unavailable")
		return
	}
	fmt.Printf("uplink_ns=[%d,%d] downlink_ns=[%d,%d]\n", uplink.LowerNS, uplink.UpperNS, downlink.LowerNS, downlink.UpperNS)
	// Widen before subtracting: two representable signed endpoints need not have
	// a representable signed width. The diagnostic tolerance stays an exact integer.
	width := new(big.Int).Sub(big.NewInt(combined.UpperNS), big.NewInt(combined.LowerNS))
	fmt.Printf("combined_ns=[%d,%d] width=%s witnesses=%d/%d adequate=%t\n", combined.LowerNS,
		combined.UpperNS, width.String(), rows[combined.LowerIndex].Sequence, rows[combined.UpperIndex].Sequence,
		width.Cmp(big.NewInt(10*nsPerMS)) < 0)

	// Output:
	// uplink_ns=[38000000,72999999] downlink_ns=[8000000,42999999]
	// combined_ns=[38000000,42999999] width=4999999 witnesses=1/9 adequate=true
}

// ExampleEstimate_gatewayCongestion demonstrates withholding time-sensitive device
// evidence when a gateway's retry queue leaves too few fresh, fast measurements.
//
// Scenario:
//   - A monitoring service has twelve exchanges at 100 ms intervals.
//   - Early deliveries are now stale; two recent exchanges have unacceptable RTT.
//   - The policy requires four usable probes, age <=450 ms and RTT <=20 ms.
//
// Process:
//   - Retain all deliveries for the diagnostic counts, without imputing missing probes.
//   - Inspect the partial numerical evidence but withhold the freshness feature.
//   - Report the exact reason counts for the gateway's retry/alert policy.
//   - After a new admitted burst, reuse the same policy at a new cutoff without
//     changing the earlier withheld feature.
//
// Complexity: O(n) time and O(1) own space; no filtered-index array is needed.
// AI-Hints: Insufficient with nonzero Used still has witnesses, but is not Bounded.
func ExampleEstimate_gatewayCongestion() {
	rows := transportTrace([]transportSample{
		{4, 5, 1}, {5, 4, 1}, {6, 5, 2}, {20, 30, 1},
		{3, 4, 2}, {5, 5, 1}, {6, 4, 3}, {4, 5, 1},
		{4, 6, 2}, {35, 35, 3}, {7, 5, 2}, {25, 35, 1},
	}, 100, 15)
	opts := clockbounds.Options{AtNS: 1250 * nsPerMS, MaxAgeNS: 450 * nsPerMS,
		MaxRTTNS: 20 * nsPerMS, DriftPPB: 0, MinProbes: 4}
	result, err := clockbounds.Estimate(context.Background(), rows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("gateway used=%d old=%d slow=%d need=%d insufficient=%t\n", result.Used, result.TooOld,
		result.TooSlow, opts.MinProbes, result.Status == clockbounds.Insufficient)
	fmt.Printf("diagnostic_ns=[%d,%d] feature_ready=%t\n", result.LowerNS, result.UpperNS, result.Status == clockbounds.Bounded)

	// Save the old decision before processing an independent, later recovery burst.
	frozen := *result
	const (
		recoveryStartMS    = 1300
		recoveryDecisionNS = 1650 * nsPerMS
		lastSequence       = 12
	)
	recovered := transportTrace([]transportSample{{4, 3, 1}, {3, 4, 2}, {5, 5, 1}, {2, 3, 2}}, 100, 15)
	// The recovery fixture is already in the same identified epoch. Translate its
	// local origin and remote stamp together; continue the certified sequence keys.
	for i := range recovered {
		recovered[i].Sequence += lastSequence
		recovered[i].SentNS += recoveryStartMS * nsPerMS
		recovered[i].ReceivedNS += recoveryStartMS * nsPerMS
		recovered[i].AvailableNS += recoveryStartMS * nsPerMS
		recovered[i].StampNS += recoveryStartMS * nsPerMS
	}
	// Retain the original delivered rows so the new result still reports all rejections.
	rows = append(rows, recovered...)
	updated, err := clockbounds.EstimateAt(context.Background(), rows, opts, recoveryDecisionNS)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("recovery used=%d old=%d slow=%d feature_ready=%t earlier_unchanged=%t\n",
		updated.Used, updated.TooOld, updated.TooSlow, updated.Status == clockbounds.Bounded, *result == frozen)

	// Output:
	// gateway used=2 old=8 slow=2 need=4 insufficient=true
	// diagnostic_ns=[10000000,19999999] feature_ready=false
	// recovery used=4 old=12 slow=0 feature_ready=true earlier_unchanged=true
}

// ExampleEstimate_conflictingSources demonstrates quarantining a mistakenly mixed
// clock cohort at a distributed market-data gateway.
//
// Scenario:
//   - Two services independently publish stamps with different constant offsets.
//   - Twelve deliveries have valid transport coordinates but were misidentified as one clock.
//   - A valid input structure cannot prove the adapter's clock-identity assumption.
//
// Process:
//   - Estimate the suspect combined cohort and inspect the conflicting original rows.
//   - Do not alter or average the two endpoints to manufacture a usable interval.
//   - Quarantine the cohort; the independently known service partition is replayed separately.
//
// Complexity: O(n) time for each scan; O(1) kernel space.
// AI-Hints: A conflict disproves at least one assumption; it does not identify the guilty clock.
func ExampleEstimate_conflictingSources() {
	rows := transportTrace([]transportSample{
		{4, 5, 1}, {6, 5, 2}, {5, 3, 1}, {3, 4, 2}, {7, 4, 1}, {4, 6, 2},
		{4, 5, 1}, {6, 5, 2}, {5, 3, 1}, {3, 4, 2}, {7, 4, 1}, {4, 6, 2},
	}, 100, 25)
	const sourceSplit = 6 // External provenance, not a partition inferred by Estimate.
	for i := sourceSplit; i < len(rows); i++ {
		rows[i].StampNS += 55 * nsPerMS // The second service uses an 80 ms offset.
	}
	ctx := context.Background()
	opts := clockbounds.Options{AtNS: 1300 * nsPerMS, MaxAgeNS: 1300 * nsPerMS,
		MaxRTTNS: 20 * nsPerMS, DriftPPB: 0, MinProbes: 12}
	mixed, err := clockbounds.Estimate(ctx, rows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Witness indexing is meaningful only after confirming the expected conflict.
	if mixed.Status != clockbounds.Conflict {
		fmt.Println("unexpected mixed status", mixed.Status)
		return
	}
	fmt.Printf("mixed conflict=%t lower_ns=%d upper_ns=%d witnesses=%d/%d\n",
		mixed.Status == clockbounds.Conflict, mixed.LowerNS, mixed.UpperNS,
		rows[mixed.LowerIndex].Sequence, rows[mixed.UpperIndex].Sequence)
	// Separate known sources; do not search for an arbitrary nonconflicting subset.
	opts.MinProbes = sourceSplit
	left, err := clockbounds.Estimate(ctx, rows[:sourceSplit], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	right, err := clockbounds.Estimate(ctx, rows[sourceSplit:], opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if left.Status != clockbounds.Bounded || right.Status != clockbounds.Bounded {
		fmt.Println("individual service evidence unavailable")
		return
	}
	fmt.Printf("service_a_ns=[%d,%d] service_b_ns=[%d,%d] mixed_ready=%t\n",
		left.LowerNS, left.UpperNS, right.LowerNS, right.UpperNS, mixed.Status == clockbounds.Bounded)

	// Output:
	// mixed conflict=true lower_ns=77000000 upper_ns=28999999 witnesses=9/4
	// service_a_ns=[22000000,28999999] service_b_ns=[77000000,83999999] mixed_ready=false
}

// ExampleEstimate_epochRestart demonstrates a robot gateway recovering from a detected
// clock step/reboot without rewriting the earlier epoch's evidence.
//
// Scenario:
//   - The gateway persists twelve exchanges from each of two identified boot sessions.
//   - A restart resets its delivery sequence and local coordinate origin.
//   - Clock identity/continuity is supplied by the adapter, not discovered by the kernel.
//
// Process:
//   - Publish a detached estimate for the first epoch and retain it unchanged.
//   - Reject accidental concatenation of the reset sequence, then replay the new epoch alone.
//   - Confirm the old result survives the new estimate and subsequent data mutation.
//
// Complexity: O(n) per epoch, O(1) kernel workspace; separate caller-owned input buffers.
// AI-Hints: Never repair a reboot by sorting both sessions or rewriting past timestamps.
func ExampleEstimate_epochRestart() {
	samples := []transportSample{
		{5, 5, 1}, {4, 4, 2}, {3, 5, 1}, {5, 3, 2}, {4, 6, 1}, {6, 4, 2},
		{5, 5, 1}, {4, 4, 2}, {3, 5, 1}, {5, 3, 2}, {4, 6, 1}, {6, 4, 2},
	}
	firstRows := transportTrace(samples, 100, 20)
	secondRows := transportTrace(samples, 100, 90)
	ctx := context.Background()
	opts := clockbounds.Options{AtNS: 1200 * nsPerMS, MaxAgeNS: 1200 * nsPerMS,
		MaxRTTNS: 20 * nsPerMS, DriftPPB: 0, MinProbes: 12}
	first, err := clockbounds.Estimate(ctx, firstRows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if first.Status != clockbounds.Bounded {
		fmt.Println("first epoch evidence unavailable")
		return
	}
	frozen := *first
	// Concatenate in actual delivery order, not by sorting incomparable local clocks.
	mixed := append(append([]clockbounds.Probe(nil), firstRows...), secondRows...)
	invalid, err := clockbounds.Estimate(ctx, mixed, opts)
	// Check the failure category before inspecting the result; no evidence may escape.
	if !errors.Is(err, clockbounds.ErrOrder) || invalid != nil {
		fmt.Printf("unexpected cross-epoch result=%+v error=%v\n", invalid, err)
		return
	}
	fmt.Println("cross_epoch_rejected=true")
	second, err := clockbounds.Estimate(ctx, secondRows, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if second.Status != clockbounds.Bounded {
		fmt.Println("second epoch evidence unavailable")
		return
	}
	// After publication, editing a caller-owned row cannot modify the saved artifact.
	firstRows[0].StampNS += 1000 * nsPerMS
	fmt.Printf("epoch_a_ns=[%d,%d] epoch_b_ns=[%d,%d] earlier_unchanged=%t\n",
		first.LowerNS, first.UpperNS, second.LowerNS, second.UpperNS, *first == frozen)

	// Output:
	// cross_epoch_rejected=true
	// epoch_a_ns=[17000000,23999999] epoch_b_ns=[87000000,93999999] earlier_unchanged=true
}
