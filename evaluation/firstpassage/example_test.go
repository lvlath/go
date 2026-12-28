// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage_test demonstrates complete causal evidence preparation and consumption.
// All readings are deterministic engineered examples, not claimed historical measurements.
package firstpassage_test

import (
	"context"
	"errors"
	"fmt"

	"github.com/lvlath/go/evaluation/firstpassage"
)

// ExampleEvaluate_equipment audits a cooling intervention on an industrial spindle.
// It distinguishes evidence of recovery from an excessive vibration event and preserves
// delayed telemetry in the time at which a supervised maintenance label may be used.
// Scenario:
//   - A service controller records one 30-second aggregate after a confirmed intervention.
//   - Recovery requires temperature at most 80 C and vibration below the alarm threshold;
//     Stop denotes vibration of at least 8 mm/s. Thresholds are illustrative, not safety limits.
//   - An early temperature record is delayed by the telemetry gateway until second 310.
//
// Process:
//   - Translate twelve temperature/vibration measurements to joint predicates in source order.
//   - Evaluate the fixed six-minute risk window at an explicit knowledge cutoff.
//   - Consume the observed witness and its maturity time for offline maintenance evaluation.
//
// Complexity: O(n) caller preparation and storage; O(n) time, O(1) auxiliary evaluation.
// AI-Hints: this retrospective label must not replace a real-time interlock or machine trip.
func ExampleEvaluate_equipment() {
	const (
		stepSeconds = int64(30)
		recoveryC   = 80
		alarmMMs    = 8.0
	)
	// Synthetic engineering trace: values are in C and RMS mm/s, not event codes.
	readings := []struct {
		temperature int
		vibration   float64
	}{
		{94, 4.8}, {93, 5.0}, {92, 5.2}, {91, 5.1},
		{90, 4.7}, {89, 4.5}, {87, 4.2}, {84, 3.8},
		{81, 3.6}, {79, 3.3}, {77, 3.0}, {76, 2.9},
	}
	// Precommit the horizon before interpreting any recovery or alarm measurement.
	w := firstpassage.Window{Origin: 0, End: int64(len(readings)) * stepSeconds, Step: stepSeconds, AsOf: 400}
	rows := make([]firstpassage.Observation, len(readings))
	for i, sample := range readings {
		// At is the aggregate endpoint; KnownAt is the release time of both channels.
		at := int64(i+1) * stepSeconds
		knownAt := at
		if i == 2 {
			// The quiet third aggregate is backfilled from the edge gateway at 310.
			knownAt = 310
		}
		rows[i] = firstpassage.Observation{
			At: at, KnownAt: knownAt, Valid: true,
			Target: sample.temperature <= recoveryC && sample.vibration < alarmMMs,
			Stop:   sample.vibration >= alarmMMs,
		}
	}
	// Check structural admission before touching the result or reading a witness index.
	r, err := firstpassage.Evaluate(context.Background(), rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	won, readyAt, valid := r.BinaryLabel()
	if r.Outcome != firstpassage.TargetFirst || !valid || !won {
		fmt.Println("recovery not established")
		return
	}
	// Report the physical witness, the amount of evidence and the earliest training admission.
	witness := readings[r.Index]
	fmt.Printf("recovery=%ds temperature=%dC vibration=%.1fmm/s confirmed=%d/%d\n", r.At, witness.temperature, witness.vibration, r.Confirmed, len(readings))
	fmt.Printf("label=%t ready=%ds delay=%ds risk-end=%ds\n", won, readyAt, readyAt-r.At, w.End)

	// Output:
	// recovery=300s temperature=79C vibration=3.3mm/s confirmed=10/12
	// label=true ready=310s delay=10s risk-end=360s
}

// ExampleEvaluate_ambiguity audits a historical barrier label using one-minute OHLC envelopes.
// It demonstrates why two observed crossings are not an observed ordering of crossings.
// Scenario:
//   - A replay dataset declares an upper target and lower stop for an already-known origin.
//   - Minute aggregates are reported as integer cents; the interval path is not recorded.
//   - A volatile sixth minute reaches both bounds. The legacy stop-priority comparator is
//     reported separately, not used as the label or as a simulated execution.
//
// Process:
//   - Prepare twelve intervals and derive independent inclusive target/stop predicates.
//   - Audit the first decisive witness and compare only the diagnostic legacy assumption.
//
// Complexity: O(n) preparation and validation; O(1) evaluation workspace.
// AI-Hints: OHLC high/low cannot identify fill price, queue priority or intrabar chronology.
func ExampleEvaluate_ambiguity() {
	const (
		minuteSeconds = int64(60)
		targetCents   = 10150
		stopCents     = 9900
	)
	// These complete envelopes model a volatile minute in a synthetic market replay.
	bars := []struct{ high, low int }{
		{10030, 9980}, {10044, 9988}, {10070, 9992}, {10085, 9975},
		{10105, 9950}, {10220, 9865}, {10170, 9910}, {10110, 9950},
		{10090, 9970}, {10060, 9945}, {10045, 9960}, {10020, 9970},
	}
	w := firstpassage.Window{Origin: 0, End: int64(len(bars)) * minuteSeconds, Step: minuteSeconds, AsOf: 750}
	rows := make([]firstpassage.Observation, len(bars))
	for i, bar := range bars {
		at := int64(i+1) * minuteSeconds
		// The adapter supplies both predicates only after the complete envelope is available.
		rows[i] = firstpassage.Observation{At: at, KnownAt: at + 2, Valid: true, Target: bar.high >= targetCents, Stop: bar.low <= stopCents}
	}
	r, err := firstpassage.Evaluate(context.Background(), rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Never read TargetWon for the ambiguous witness; retain the original status.
	_, _, valid := r.BinaryLabel()
	if r.Outcome != firstpassage.Ambiguous || valid {
		fmt.Println("expected unresolved double crossing")
		return
	}
	bar := bars[r.Index]
	fmt.Printf("double-crossing minute=%d high=%d low=%d known=%ds confirmed=%d\n", r.At/minuteSeconds, bar.high, bar.low, r.KnownAt, r.Confirmed)
	fmt.Printf("binary-label-valid=%t legacy-stop-priority-would-be-negative=%t\n", valid, rows[r.Index].Stop)

	// Output:
	// double-crossing minute=6 high=10220 low=9865 known=362s confirmed=6
	// binary-label-valid=false legacy-stop-priority-would-be-negative=true
}

// ExampleEvaluate_loss audits recovery after a cold-chain compressor restart.
// It separates a missing gateway packet from a later explicit declaration of irrecoverable data.
// Scenario:
//   - The quality audit expects a temperature and current measurement every ten seconds.
//   - The fourth packet has not arrived; the sixth observed sample already suggests recovery.
//   - A later reconciliation at second 145 establishes that the fourth packet cannot be recovered.
//
// Process:
//   - Preserve the absent row in the first snapshot by omitting it, not by inventing values.
//   - Add an explicitly invalid observation for the later finalized-loss revision.
//   - Retain both uncertainty reasons and their distinct availability times in the audit ledger.
//
// Complexity: O(n) preparation, O(n) evaluation time and O(1) evaluation workspace.
// AI-Hints: neither timeout nor recovery is established across an unobserved mandatory tick.
func ExampleEvaluate_loss() {
	const (
		stepSeconds = int64(10)
		recoveryC   = 5.0
		alarmAmps   = 15.0
		missingSlot = 3 // Zero-based planned slot, not a source-slice index.
	)
	// The fourth position contains no measurements; its payload is never used.
	readings := []struct{ temperature, current float64 }{
		{9.2, 10.1}, {8.8, 10.3}, {8.0, 10.0}, {},
		{5.8, 9.8}, {4.9, 9.5}, {4.7, 9.2}, {4.6, 9.3},
		{4.5, 9.1}, {4.5, 9.0}, {4.4, 9.0}, {4.3, 8.9},
	}
	w := firstpassage.Window{Origin: 0, End: 120, Step: stepSeconds, AsOf: 130}
	// Build separate caller-owned revisions; no historical row is rewritten in place.
	sparse := make([]firstpassage.Observation, 0, len(readings)-1)
	finalized := make([]firstpassage.Observation, 0, len(readings))
	for i, sample := range readings {
		at := int64(i+1) * stepSeconds
		if i == missingSlot {
			// A late final-loss assertion is evidence of loss, not evidence of false predicates.
			finalized = append(finalized, firstpassage.Observation{At: at, KnownAt: 145})
			continue
		}
		row := firstpassage.Observation{At: at, KnownAt: at + 1, Valid: true, Target: sample.temperature <= recoveryC, Stop: sample.current >= alarmAmps}
		sparse = append(sparse, row)
		finalized = append(finalized, row)
	}
	ctx := context.Background()
	pending, err := firstpassage.Evaluate(ctx, sparse, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	censored, err := firstpassage.EvaluateAt(ctx, finalized, w, 145)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Use the reason and full evidence, not a false TargetWon, in data-quality reporting.
	fmt.Printf("pending=%t tick=%d index=%d confirmed=%d prefix-known=%d valid=%t\n", pending.Outcome == firstpassage.Pending, pending.At, pending.Index, pending.Confirmed, pending.KnownAt, pending.LabelValid)
	fmt.Printf("censored=%t tick=%d index=%d confirmed=%d loss-known=%d valid=%t\n", censored.Outcome == firstpassage.Censored, censored.At, censored.Index, censored.Confirmed, censored.KnownAt, censored.LabelValid)

	// Output:
	// pending=true tick=40 index=-1 confirmed=3 prefix-known=31 valid=false
	// censored=true tick=40 index=3 confirmed=3 loss-known=145 valid=false
}

// ExampleEvaluate_revision audits a rollback-versus-recovery label for a software deployment.
// A delayed quiet sample can postpone the proof of first recovery after the recovery event itself.
// Scenario:
//   - A rollout begins at second 100. Ten-second monitoring windows record latency and error rate.
//   - Recovery is p95 latency<=200ms and errors<1%; rollback evidence is errors>=5%.
//   - The first quiet aggregate is delivered at 145, although recovery is visible at 120.
//
// Process:
//   - Prepare twelve source rows, then construct independent available snapshots at 144, 145
//     and 220 by applying source availability upstream of EvaluateAt.
//   - Preserve the first unresolved result and prove that valid future suffixes do not change
//     the established early label. Deliberately reject an improperly future-populated snapshot.
//
// Complexity: O(n) per caller snapshot and evaluation; O(1) evaluation workspace.
// AI-Hints: the availability of the earliest event is not the availability of the proof.
func ExampleEvaluate_revision() {
	const (
		origin          = int64(100)
		step            = int64(10)
		latencyTargetMS = 200
		rollbackPct     = 5.0
	)
	measurements := []struct {
		latencyMS int
		errorPct  float64
	}{
		{260, 2.4}, {185, 0.8}, {310, 5.8}, {220, 1.3},
		{198, 0.7}, {187, 0.5}, {176, 0.4}, {172, 0.3},
		{180, 0.4}, {177, 0.3}, {171, 0.2}, {169, 0.2},
	}
	w := firstpassage.Window{Origin: origin, End: origin + step*int64(len(measurements)), Step: step, AsOf: 220}
	source := make([]firstpassage.Observation, len(measurements))
	for i, sample := range measurements {
		at := origin + step*int64(i+1)
		known := at
		if i == 0 {
			known = 145
		}
		source[i] = firstpassage.Observation{At: at, KnownAt: known, Valid: true, Target: sample.latencyMS <= latencyTargetMS && sample.errorPct < 1.0, Stop: sample.errorPct >= rollbackPct}
	}
	ctx := context.Background()
	// Reconcile each immutable knowledge cut without sorting by delivery time.
	for _, cut := range []int64{144, 145, 220} {
		available := make([]firstpassage.Observation, 0, len(source))
		for _, row := range source {
			if row.KnownAt <= cut {
				available = append(available, row)
			}
		}
		r, err := firstpassage.EvaluateAt(ctx, available, w, cut)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		won, readyAt, valid := r.BinaryLabel()
		fmt.Printf("cut=%d rows=%d pending=%t tick=%d evidence=%d confirmed=%d label=(%t,%d,%t)\n", cut, len(available), r.Outcome == firstpassage.Pending, r.At, r.KnownAt, r.Confirmed, won, readyAt, valid)
	}
	// Supplying a future record is a contract failure even if the caller expects Pending.
	_, err := firstpassage.EvaluateAt(ctx, source, w, 144)
	fmt.Printf("unfiltered-future-rejected=%t horizon-unchanged=%d\n", errors.Is(err, firstpassage.ErrTime), w.End)

	// Output:
	// cut=144 rows=3 pending=true tick=110 evidence=100 confirmed=0 label=(false,0,false)
	// cut=145 rows=4 pending=false tick=120 evidence=145 confirmed=2 label=(true,145,true)
	// cut=220 rows=12 pending=false tick=120 evidence=145 confirmed=2 label=(true,145,true)
	// unfiltered-future-rejected=true horizon-unchanged=220
}

// ExampleEvaluate_timeout audits a one-hour pressure challenge on a water-distribution pump.
// It distinguishes a complete negative target-first label from an incomplete final sample.
// Scenario:
//   - Twelve five-minute pressure aggregates follow a known baseline; upper and lower
//     thresholds define independent events for an offline response-quality study.
//   - All observed pressure values stay within the declared bounds, including End.
//
// Process:
//   - Evaluate the full observation window, then compare a separate incomplete tail snapshot
//     and a counterfactual final reading at the inclusive target threshold.
//   - Consume timeout as a valid negative label, never as a financial or mechanical failure.
//
// Complexity: O(n) preparation and evaluation, O(1) evaluation workspace.
// AI-Hints: the final sample is part of the episode; check its events before declaring timeout.
func ExampleEvaluate_timeout() {
	const (
		stepMinutes = int64(5)
		targetKPa   = 430
		stopKPa     = 350
	)
	pressure := []int{387, 392, 398, 405, 410, 408, 401, 396, 389, 385, 382, 380}
	w := firstpassage.Window{Origin: 0, End: stepMinutes * int64(len(pressure)), Step: stepMinutes, AsOf: 65}
	rows := make([]firstpassage.Observation, len(pressure))
	for i, kPa := range pressure {
		at := stepMinutes * int64(i+1)
		rows[i] = firstpassage.Observation{At: at, KnownAt: at, Valid: true, Target: kPa >= targetKPa, Stop: kPa <= stopKPa}
	}
	ctx := context.Background()
	complete, err := firstpassage.Evaluate(ctx, rows, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	won, ready, valid := complete.BinaryLabel()
	fmt.Printf("timeout=%t observed=%d/%d label=(%t,%d,%t)\n", complete.Outcome == firstpassage.Timeout, complete.Confirmed, len(pressure), won, ready, valid)
	// The same risk window without its final row cannot establish the negative label.
	incomplete, err := firstpassage.Evaluate(ctx, rows[:len(rows)-1], w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("missing-tail=%t expected=%d confirmed=%d valid=%t\n", incomplete.Outcome == firstpassage.Pending, incomplete.At, incomplete.Confirmed, incomplete.LabelValid)
	// A separate engineered final-row counterexample demonstrates the inclusive endpoint.
	counterfactual := append([]firstpassage.Observation(nil), rows...)
	counterfactual[len(counterfactual)-1].Target = true // Suppose the final pressure is 430 kPa.
	terminal, err := firstpassage.Evaluate(ctx, counterfactual, w)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("inclusive-target=%t at=%d confirmed=%d valid=%t\n", terminal.Outcome == firstpassage.TargetFirst, terminal.At, terminal.Confirmed, terminal.LabelValid)

	// Output:
	// timeout=true observed=12/12 label=(false,60,true)
	// missing-tail=true expected=60 confirmed=11 valid=false
	// inclusive-target=true at=60 confirmed=12 valid=true
}
