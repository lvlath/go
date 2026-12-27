// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof_test demonstrates realistic, deterministic decision-clock workflows.
// Measurements are engineered to reproduce operational failures, not historical
// market or plant records. Thresholds are illustrative caller-owned policies;
// no example certifies machinery safety, executable quotes, or profitability.
package asof_test

import (
	"context"
	"fmt"
	"slices"

	"github.com/lvlath/go/timeseries/asof"
)

// ExampleJoin_sensorCorrection audits a motor-temperature monitoring gateway.
// A maintenance dashboard must decide whether a recent winding-temperature
// measurement is usable before classifying it against an inspection threshold.
//
// Scenario:
//   - The gateway delivers a corrected older reading after a newer sample.
//   - A calibration fault invalidates the winning sample at second 8; its
//     correction is delivered at second 9, exactly at the inclusive age limit.
//   - No previous reading may stand in for the invalid or expired winner.
//
// Process:
//   - Preserve arrival order and the original Celsius payload positions.
//   - Align eleven inspection cutoffs using a three-second age limit.
//   - For Ready rows only, classify temperature >= 72.5 C for maintenance review.
//     Missing, Invalid and Stale request fresh evidence, not a control command.
//
// Complexity: O(n+q) alignment and O(q) reporting; thresholds are illustrative,
// not a certified motor protection or shutdown policy.
func ExampleJoin_sensorCorrection() {
	observations := []asof.Observation{
		secondsObservation(0, 1, 0, true), secondsObservation(2, 2, 0, true),
		secondsObservation(4, 5, 0, true), secondsObservation(2, 6, 1, true),
		secondsObservation(6, 7, 0, true), secondsObservation(6, 8, 1, false),
		secondsObservation(6, 9, 2, true), secondsObservation(10, 11, 0, true),
		secondsObservation(8, 12, 0, true), secondsObservation(12, 13, 0, true),
		secondsObservation(14, 15, 0, true), secondsObservation(16, 17, 0, true),
	}
	temperatures := []float64{68.2, 69.1, 70.4, 69.0, 72.8, 0, 71.6, 72.0, 71.9, 73.1, 74.0, 73.8}
	queries := secondsQueries(0, 1, 6, 7, 8, 9, 10, 12, 14, 17, 21)
	result, err := exampleJoin(observations, queries, 3)
	if err != nil {
		fmt.Println(err)
		return
	}
	// The maintenance policy is intentionally separate from evidence validity.
	const inspectionTemperature = 72.5
	reportEvidence(result, observations, queries, temperatures, "C", func(value float64) string {
		if value >= inspectionTemperature {
			return "inspect"
		}
		return "monitor"
	})
	// Output:
	// t=0s index=-1 age=0s Missing evidence=none action=withhold
	// t=1s index=0 age=1s Ready event=0s available=1s rev=0 value=68.20C action=monitor
	// t=6s index=2 age=2s Ready event=4s available=5s rev=0 value=70.40C action=monitor
	// t=7s index=4 age=1s Ready event=6s available=7s rev=0 value=72.80C action=inspect
	// t=8s index=5 age=2s Invalid event=6s available=8s rev=1 action=withhold
	// t=9s index=6 age=3s Ready event=6s available=9s rev=2 value=71.60C action=monitor
	// t=10s index=6 age=4s Stale event=6s available=9s rev=2 action=withhold
	// t=12s index=7 age=2s Ready event=10s available=11s rev=0 value=72.00C action=monitor
	// t=14s index=9 age=2s Ready event=12s available=13s rev=0 value=73.10C action=inspect
	// t=17s index=11 age=1s Ready event=16s available=17s rev=0 value=73.80C action=inspect
	// t=21s index=11 age=5s Stale event=16s available=17s rev=0 action=withhold
	// consumed=12 ready=7/11 missing=1 invalid=1 stale=2
}

// ExampleJoin_candleRevision audits an indicative mark from a confirmed market journal.
// The reporting system must use the version actually available when a portfolio
// mark was issued, even when the vendor later withdraws or corrects a close.
//
// Scenario:
//   - A delayed correction to an older bar cannot replace the latest event.
//   - At second 8 two revisions arrive together; the higher version wins both
//     repeated decisions. At second 10 the vendor withdraws that event.
//   - A retransmitted invalid revision updates evidence identity, not event age.
//
// Process:
//   - Use explicit five-second freshness and preserve every scheduled cutoff.
//   - For each Ready witness, compute an indicative notional for two units.
//   - Record all withheld marks, including invalid/stale versions with indices.
//
// Use case: append-only research/valuation audit, not an executable quote,
// exchange order, trade recommendation, or independent pair of repeated decisions.
// Complexity: O(n+q) alignment plus O(q) scalar reporting.
func ExampleJoin_candleRevision() {
	observations := []asof.Observation{
		secondsObservation(1, 2, 0, true), secondsObservation(3, 4, 0, true),
		secondsObservation(5, 6, 0, true), secondsObservation(3, 7, 1, true),
		secondsObservation(5, 8, 1, false), secondsObservation(5, 8, 2, true),
		secondsObservation(5, 9, 1, false), secondsObservation(5, 10, 3, false),
		secondsObservation(5, 11, 3, false), secondsObservation(7, 12, 0, true),
		secondsObservation(9, 13, 0, true), secondsObservation(12, 14, 0, true),
	}
	closes := []float64{100, 101, 103, 100.5, 0, 102.5, 0, 0, 0, 104, 105, 104.5}
	queries := secondsQueries(1, 6, 7, 8, 8, 9, 10, 11, 12, 14)
	result, err := exampleJoin(observations, queries, 5)
	if err != nil {
		fmt.Println(err)
		return
	}
	// A mark is a report on a fixed position; no execution is inferred.
	const positionUnits = 2.0
	reportEvidence(result, observations, queries, closes, "USD", func(value float64) string {
		return fmt.Sprintf("notional=%.2fUSD", positionUnits*value)
	})
	// Output:
	// t=1s index=-1 age=0s Missing evidence=none action=withhold
	// t=6s index=2 age=1s Ready event=5s available=6s rev=0 value=103.00USD action=notional=206.00USD
	// t=7s index=2 age=2s Ready event=5s available=6s rev=0 value=103.00USD action=notional=206.00USD
	// t=8s index=5 age=3s Ready event=5s available=8s rev=2 value=102.50USD action=notional=205.00USD
	// t=8s index=5 age=3s Ready event=5s available=8s rev=2 value=102.50USD action=notional=205.00USD
	// t=9s index=5 age=4s Ready event=5s available=8s rev=2 value=102.50USD action=notional=205.00USD
	// t=10s index=7 age=5s Invalid event=5s available=10s rev=3 action=withhold
	// t=11s index=8 age=6s Invalid event=5s available=11s rev=3 action=withhold
	// t=12s index=9 age=5s Ready event=7s available=12s rev=0 value=104.00USD action=notional=208.00USD
	// t=14s index=11 age=2s Ready event=12s available=14s rev=0 value=104.50USD action=notional=209.00USD
	// consumed=12 ready=7/10 missing=1 invalid=2 stale=0
}

// ExampleJoin_quoteOutage monitors the quality of a quote-spread feature feed.
// A downstream research service should distinguish missing frames, stale backlog,
// and genuinely fresh observations before admitting a spread measurement.
//
// Scenario:
//   - A source outage delays several consecutive quote updates.
//   - The reconnect drains a backlog at seconds 15..17; fresh reception does
//     not imply fresh market state. At second 18 a locked spread is valid zero.
//
// Process:
//   - Align scheduled cutoffs with a two-second event-age budget.
//   - Report exact source coordinates even when the measurement is withheld.
//   - Classify ready spreads above 1.25 bps for separate width review; a locked
//     spread remains numerically valid but is not proof of executable liquidity.
//
// Complexity: O(n+q) alignment and O(q) report generation, without gap filling.
func ExampleJoin_quoteOutage() {
	observations := []asof.Observation{
		secondsObservation(2, 4, 0, true), secondsObservation(3, 5, 0, true),
		secondsObservation(5, 6, 0, true), secondsObservation(7, 8, 0, true),
		secondsObservation(8, 10, 0, true), secondsObservation(9, 15, 0, true),
		secondsObservation(10, 16, 0, true), secondsObservation(12, 17, 0, true),
		secondsObservation(18, 18, 0, true), secondsObservation(19, 20, 0, true),
		secondsObservation(20, 21, 0, true), secondsObservation(22, 23, 0, true),
	}
	// An engineered spread in basis points, not a security price; zero is legal.
	spreads := []float64{1.2, 1.1, 1.4, 1.5, 1.3, 1.0, 1.1, 1.2, 0, 0.8, 0.9, 1.0}
	queries := secondsQueries(0, 4, 8, 10, 12, 15, 17, 18, 20, 23)
	result, err := exampleJoin(observations, queries, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Admission and the spread policy are independent; zero does not mean absence.
	const widthLimit = 1.25
	reportEvidence(result, observations, queries, spreads, "bps", func(value float64) string {
		if value > widthLimit {
			return "wide-spread"
		}
		return "width-pass"
	})
	// Output:
	// t=0s index=-1 age=0s Missing evidence=none action=withhold
	// t=4s index=0 age=2s Ready event=2s available=4s rev=0 value=1.20bps action=width-pass
	// t=8s index=3 age=1s Ready event=7s available=8s rev=0 value=1.50bps action=wide-spread
	// t=10s index=4 age=2s Ready event=8s available=10s rev=0 value=1.30bps action=wide-spread
	// t=12s index=4 age=4s Stale event=8s available=10s rev=0 action=withhold
	// t=15s index=5 age=6s Stale event=9s available=15s rev=0 action=withhold
	// t=17s index=7 age=5s Stale event=12s available=17s rev=0 action=withhold
	// t=18s index=8 age=0s Ready event=18s available=18s rev=0 value=0.00bps action=width-pass
	// t=20s index=9 age=1s Ready event=19s available=20s rev=0 value=0.80bps action=width-pass
	// t=23s index=11 age=1s Ready event=22s available=23s rev=0 value=1.00bps action=width-pass
	// consumed=12 ready=6/10 missing=1 invalid=0 stale=3
}

// ExampleJoin_sessionRestart audits two independent vibration-monitor sessions.
// A maintenance gateway restarts its relative clock after a power interruption;
// evidence from the previous shaft run must not leak into the new session.
//
// Scenario:
//   - Each session contains twelve RMS vibration measurements in mm/s.
//   - The first dashboard permits two seconds of age; the restarted calibration
//     audit requires exact-time samples. Delayed data remain observable but not ready.
//
// Process:
//   - Keep distinct session slices and payload arrays, both starting at time zero.
//   - Use Join for the first session and JoinExact for the stricter second one.
//   - Record a separate maintenance-review flag for Ready values >= 2.2 mm/s.
//
// Complexity: O(n1+q1+n2+q2) time and detached O(q1+q2) result storage.
// The thresholds are example policy, not a machinery standard or safety limit.
func ExampleJoin_sessionRestart() {
	previous := []asof.Observation{
		secondsObservation(0, 0, 0, true), secondsObservation(1, 1, 0, true),
		secondsObservation(2, 2, 0, true), secondsObservation(3, 4, 0, true),
		secondsObservation(5, 5, 0, true), secondsObservation(6, 7, 0, true),
		secondsObservation(9, 9, 0, true), secondsObservation(11, 12, 0, true),
		secondsObservation(13, 13, 0, true), secondsObservation(13, 14, 1, false),
		secondsObservation(15, 15, 0, true), secondsObservation(17, 18, 0, true),
	}
	current := []asof.Observation{
		secondsObservation(1, 2, 0, true), secondsObservation(3, 3, 0, true),
		secondsObservation(4, 5, 0, true), secondsObservation(6, 6, 0, true),
		secondsObservation(7, 8, 0, true), secondsObservation(9, 9, 0, true),
		secondsObservation(10, 11, 0, true), secondsObservation(12, 12, 0, false),
		secondsObservation(12, 13, 1, true), secondsObservation(14, 14, 0, true),
		secondsObservation(15, 16, 0, true), secondsObservation(17, 17, 0, true),
	}
	before := []float64{2.0, 2.1, 2.2, 2.1, 2.0, 2.2, 2.3, 2.4, 2.2, 0, 2.1, 2.0}
	after := []float64{1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.1, 0, 2.0, 2.2, 2.3, 2.4}
	q1 := secondsQueries(0, 4, 7, 8, 9, 12, 13, 14, 15, 18, 20)
	r1, err := exampleJoin(previous, q1, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Keep session-specific provenance even though numeric clocks may overlap.
	const inspectionVibration = 2.2
	policy := func(value float64) string {
		if value >= inspectionVibration {
			return "inspect"
		}
		return "monitor"
	}
	fmt.Println("previous session, max age 2s")
	reportEvidence(r1, previous, q1, before, "mm/s", policy)
	q2 := secondsQueries(0, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17)
	r2, err := asof.JoinExact(context.Background(), current, q2, exampleObservationBudget, exampleQueryBudget)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("new session, exact event time")
	reportEvidence(r2, current, q2, after, "mm/s", policy)
	// Output:
	// previous session, max age 2s
	// t=0s index=0 age=0s Ready event=0s available=0s rev=0 value=2.00mm/s action=monitor
	// t=4s index=3 age=1s Ready event=3s available=4s rev=0 value=2.10mm/s action=monitor
	// t=7s index=5 age=1s Ready event=6s available=7s rev=0 value=2.20mm/s action=inspect
	// t=8s index=5 age=2s Ready event=6s available=7s rev=0 value=2.20mm/s action=inspect
	// t=9s index=6 age=0s Ready event=9s available=9s rev=0 value=2.30mm/s action=inspect
	// t=12s index=7 age=1s Ready event=11s available=12s rev=0 value=2.40mm/s action=inspect
	// t=13s index=8 age=0s Ready event=13s available=13s rev=0 value=2.20mm/s action=inspect
	// t=14s index=9 age=1s Invalid event=13s available=14s rev=1 action=withhold
	// t=15s index=10 age=0s Ready event=15s available=15s rev=0 value=2.10mm/s action=monitor
	// t=18s index=11 age=1s Ready event=17s available=18s rev=0 value=2.00mm/s action=monitor
	// t=20s index=11 age=3s Stale event=17s available=18s rev=0 action=withhold
	// consumed=12 ready=9/11 missing=0 invalid=1 stale=1
	// new session, exact event time
	// t=0s index=-1 age=0s Missing evidence=none action=withhold
	// t=2s index=0 age=1s Stale event=1s available=2s rev=0 action=withhold
	// t=3s index=1 age=0s Ready event=3s available=3s rev=0 value=1.90mm/s action=monitor
	// t=5s index=2 age=1s Stale event=4s available=5s rev=0 action=withhold
	// t=6s index=3 age=0s Ready event=6s available=6s rev=0 value=2.10mm/s action=monitor
	// t=8s index=4 age=1s Stale event=7s available=8s rev=0 action=withhold
	// t=9s index=5 age=0s Ready event=9s available=9s rev=0 value=2.30mm/s action=inspect
	// t=10s index=5 age=1s Stale event=9s available=9s rev=0 action=withhold
	// t=11s index=6 age=1s Stale event=10s available=11s rev=0 action=withhold
	// t=12s index=7 age=0s Invalid event=12s available=12s rev=0 action=withhold
	// t=13s index=8 age=1s Stale event=12s available=13s rev=1 action=withhold
	// t=14s index=9 age=0s Ready event=14s available=14s rev=0 value=2.20mm/s action=inspect
	// t=16s index=10 age=1s Stale event=15s available=16s rev=0 action=withhold
	// t=17s index=11 age=0s Ready event=17s available=17s rev=0 value=2.40mm/s action=inspect
	// consumed=12 ready=5/14 missing=1 invalid=1 stale=7
}

// ExampleJoin_prefixReplay audits a water-treatment pump's historical flow evidence.
// An incident reviewer must reconstruct the same earlier dashboard decisions
// after late gateway data and invalidation messages have been appended.
//
// Scenario:
//   - Freeze four decision witnesses from the six-row prefix before second 9.
//   - Append six delayed/corrected deliveries; an older event and an invalid
//     winning version cannot silently repair earlier issued evidence.
//   - Later decisions recover only when the event itself meets the age bound.
//
// Process:
//   - Compare frozen and replayed matches in their original coordinates.
//   - Use JoinAt for an isolated second-8 incident audit and verify its witness.
//   - Report Ready flow rates in L/min with an illustrative low-flow review flag.
//
// Complexity: O(n+q) batch replay and O(n) one-off audit; do not call JoinAt
// for every decision. This reproduces evidence, not physical controller safety.
func ExampleJoin_prefixReplay() {
	prefix := []asof.Observation{
		secondsObservation(0, 0, 0, true), secondsObservation(1, 1, 0, true),
		secondsObservation(2, 3, 0, true), secondsObservation(3, 4, 0, true),
		secondsObservation(4, 5, 0, true), secondsObservation(5, 6, 0, true),
	}
	full := append(slices.Clone(prefix),
		secondsObservation(4, 9, 1, true), secondsObservation(5, 10, 1, false),
		secondsObservation(7, 11, 0, true), secondsObservation(10, 12, 0, true),
		secondsObservation(13, 13, 0, true), secondsObservation(14, 15, 0, true))
	flows := []float64{18.0, 18.2, 18.1, 18.4, 18.5, 18.6, 18.3, 0, 18.8, 19.1, 19.2, 19.3}
	early := secondsQueries(0, 3, 6, 8)
	all := secondsQueries(0, 3, 6, 8, 9, 10, 11, 12, 13, 15, 17)
	frozen, err := exampleJoin(prefix, early, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	replay, err := exampleJoin(full, all, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("unchanged early decisions=%t prefix consumed=%d\n", slices.Equal(frozen.Matches, replay.Matches[:len(early)]), frozen.Consumed)
	// Reconstruct one investigated decision without changing the batch semantics.
	const auditCutoffSeconds = 8
	point, err := asof.JoinAt(context.Background(), full, auditCutoffSeconds*secondNS,
		asof.Options{MaxAgeNS: 2 * secondNS, MaxObservations: exampleObservationBudget, MaxQueries: 1})
	if err != nil {
		fmt.Println(err)
		return
	}
	witness, ok := point.At(0)
	fmt.Printf("isolated audit same=%t consumed=%d\n", ok && witness == frozen.Matches[len(early)-1], point.Consumed)
	const lowFlow = 18.5
	reportEvidence(replay, full, all, flows, "L/min", func(value float64) string {
		if value < lowFlow {
			return "low-flow-review"
		}
		return "monitor"
	})
	// Output:
	// unchanged early decisions=true prefix consumed=6
	// isolated audit same=true consumed=6
	// t=0s index=0 age=0s Ready event=0s available=0s rev=0 value=18.00L/min action=low-flow-review
	// t=3s index=2 age=1s Ready event=2s available=3s rev=0 value=18.10L/min action=low-flow-review
	// t=6s index=5 age=1s Ready event=5s available=6s rev=0 value=18.60L/min action=monitor
	// t=8s index=5 age=3s Stale event=5s available=6s rev=0 action=withhold
	// t=9s index=5 age=4s Stale event=5s available=6s rev=0 action=withhold
	// t=10s index=7 age=5s Invalid event=5s available=10s rev=1 action=withhold
	// t=11s index=8 age=4s Stale event=7s available=11s rev=0 action=withhold
	// t=12s index=9 age=2s Ready event=10s available=12s rev=0 value=19.10L/min action=monitor
	// t=13s index=10 age=0s Ready event=13s available=13s rev=0 value=19.20L/min action=monitor
	// t=15s index=11 age=1s Ready event=14s available=15s rev=0 value=19.30L/min action=monitor
	// t=17s index=11 age=3s Stale event=14s available=15s rev=0 action=withhold
	// consumed=12 ready=6/11 missing=0 invalid=1 stale=4
}
