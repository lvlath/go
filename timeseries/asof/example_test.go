// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Executable scenarios use engineered, not historical, measurements. Payloads
// stay in caller-owned arrays. Invalid and stale evidence is printed, never read.
package asof_test

import (
	"context"
	"fmt"
	"slices"

	"github.com/lvlath/go/timeseries/asof"
)

const secondNS int64 = 1_000_000_000

// secondsObservation keeps fixture coordinates readable while Join receives
// nanoseconds. These small engineered timestamps are safe to scale exactly.
func secondsObservation(event, available int64, revision uint64, valid bool) asof.Observation {
	return obs(event*secondNS, available*secondNS, revision, valid)
}

func secondsQueries(seconds ...int64) []asof.Query {
	queries := make([]asof.Query, len(seconds))
	for i, t := range seconds {
		queries[i].DecisionNS = t * secondNS
	}
	return queries
}

func exampleJoin(observations []asof.Observation, queries []asof.Query, ageSeconds int64) (*asof.JoinResult, error) {
	return asof.Join(context.Background(), observations, queries, limits(ageSeconds*secondNS, len(observations), len(queries)))
}

// reportEvidence shows the witness even for blocked versions, and dereferences
// payloads only on Ready. Original input and query coordinates are preserved.
func reportEvidence(result *asof.JoinResult, queries []asof.Query, payload []float64) {
	for i, q := range queries {
		m, ok := result.At(i)
		if !ok {
			fmt.Println("unexpected missing result position")
			return
		}
		fmt.Printf("t=%ds index=%d age=%ds %s", q.DecisionNS/secondNS, m.Index, m.AgeNS/secondNS, statusName(m.Status))
		if m.Status == asof.Ready {
			fmt.Printf(" value=%.2f\n", payload[m.Index])
		} else {
			fmt.Println(" value=withheld")
		}
	}
	fmt.Printf("consumed=%d\n", result.Consumed)
}

// ExampleJoin_sensorCorrection models a motor-temperature sensor whose gateway
// delivers historical corrections and an invalid calibration result. The newer
// measurement is retained when a delayed older correction arrives; only a new
// valid revision of the winning measurement or a newer event can restore use.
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
	reportEvidence(result, queries, temperatures)
	// Output:
	// t=0s index=-1 age=0s Missing value=withheld
	// t=1s index=0 age=1s Ready value=68.20
	// t=6s index=2 age=2s Ready value=70.40
	// t=7s index=4 age=1s Ready value=72.80
	// t=8s index=5 age=2s Invalid value=withheld
	// t=9s index=6 age=3s Ready value=71.60
	// t=10s index=6 age=4s Stale value=withheld
	// t=12s index=7 age=2s Ready value=72.00
	// t=14s index=9 age=2s Ready value=73.10
	// t=17s index=11 age=1s Ready value=73.80
	// t=21s index=11 age=5s Stale value=withheld
	// consumed=12
}

// ExampleJoin_candleRevision aligns a journal of confirmed candle closes.
// A vendor correction invalidates a candle; neither an older close nor a late
// lower revision may be substituted. The same-time batch is consumed in full.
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
	reportEvidence(result, queries, closes)
	// Output:
	// t=1s index=-1 age=0s Missing value=withheld
	// t=6s index=2 age=1s Ready value=103.00
	// t=7s index=2 age=2s Ready value=103.00
	// t=8s index=5 age=3s Ready value=102.50
	// t=8s index=5 age=3s Ready value=102.50
	// t=9s index=5 age=4s Ready value=102.50
	// t=10s index=7 age=5s Invalid value=withheld
	// t=11s index=8 age=6s Invalid value=withheld
	// t=12s index=9 age=5s Ready value=104.00
	// t=14s index=11 age=2s Ready value=104.50
	// consumed=12
}

// ExampleJoin_quoteOutage illustrates a delayed instrument feed. Delivery
// resumes during an outage with an already stale event; that arrival cannot
// authorize a decision. A legitimately zero measurement remains Ready (the
// caller, not Join, decides whether a particular financial payload is usable).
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
	reportEvidence(result, queries, spreads)
	// Output:
	// t=0s index=-1 age=0s Missing value=withheld
	// t=4s index=0 age=2s Ready value=1.20
	// t=8s index=3 age=1s Ready value=1.50
	// t=10s index=4 age=2s Ready value=1.30
	// t=12s index=4 age=4s Stale value=withheld
	// t=15s index=5 age=6s Stale value=withheld
	// t=17s index=7 age=5s Stale value=withheld
	// t=18s index=8 age=0s Ready value=0.00
	// t=20s index=9 age=1s Ready value=0.80
	// t=23s index=11 age=1s Ready value=1.00
	// consumed=12
}

// ExampleJoin_sessionRestart uses two independent acquisition sessions after
// a gateway restart. The second session starts from zero and must not inherit
// a prior winner. It also compares inclusive freshness against exact-time age.
func ExampleJoin_sessionRestart() {
	previous := []asof.Observation{
		secondsObservation(0, 0, 0, true), secondsObservation(1, 1, 0, true),
		secondsObservation(2, 2, 0, true), secondsObservation(3, 4, 0, true),
		secondsObservation(5, 5, 0, true), secondsObservation(6, 7, 0, true),
	}
	current := []asof.Observation{
		secondsObservation(1, 2, 0, true), secondsObservation(3, 3, 0, true),
		secondsObservation(4, 5, 0, true), secondsObservation(6, 6, 0, true),
		secondsObservation(7, 8, 0, true), secondsObservation(9, 9, 0, true),
	}
	before := []float64{2.0, 2.1, 2.2, 2.1, 2.0, 2.2}
	after := []float64{1.8, 1.9, 2.0, 2.1, 2.2, 2.3}
	q1 := secondsQueries(0, 4, 7, 8, 9)
	r1, err := exampleJoin(previous, q1, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("previous session, max age 2s")
	reportEvidence(r1, q1, before)
	q2 := secondsQueries(0, 2, 3, 5, 6, 8, 9, 10)
	r2, err := exampleJoin(current, q2, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("new session, exact event time")
	reportEvidence(r2, q2, after)
	// Output:
	// previous session, max age 2s
	// t=0s index=0 age=0s Ready value=2.00
	// t=4s index=3 age=1s Ready value=2.10
	// t=7s index=5 age=1s Ready value=2.20
	// t=8s index=5 age=2s Ready value=2.20
	// t=9s index=5 age=3s Stale value=withheld
	// consumed=6
	// new session, exact event time
	// t=0s index=-1 age=0s Missing value=withheld
	// t=2s index=0 age=1s Stale value=withheld
	// t=3s index=1 age=0s Ready value=1.90
	// t=5s index=2 age=1s Stale value=withheld
	// t=6s index=3 age=0s Ready value=2.10
	// t=8s index=4 age=1s Stale value=withheld
	// t=9s index=5 age=0s Ready value=2.30
	// t=10s index=5 age=1s Stale value=withheld
	// consumed=6
}

// ExampleJoin_prefixReplay freezes a flow-rate controller's early evidence,
// then appends late deliveries and corrections. The old decisions must remain
// byte-for-byte equivalent in their scalar fields, while later decisions may
// recover freshness only on an actually available, sufficiently recent event.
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
	reportEvidence(replay, all, flows)
	// Output:
	// unchanged early decisions=true prefix consumed=6
	// t=0s index=0 age=0s Ready value=18.00
	// t=3s index=2 age=1s Ready value=18.10
	// t=6s index=5 age=1s Ready value=18.60
	// t=8s index=5 age=3s Stale value=withheld
	// t=9s index=5 age=4s Stale value=withheld
	// t=10s index=7 age=5s Invalid value=withheld
	// t=11s index=8 age=4s Stale value=withheld
	// t=12s index=9 age=2s Ready value=19.10
	// t=13s index=10 age=0s Ready value=19.20
	// t=15s index=11 age=1s Ready value=19.30
	// t=17s index=11 age=3s Stale value=withheld
	// consumed=12
}
