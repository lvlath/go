// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof defines original-index evidence and detached results.
// This file defines the scalar evidence carriers and their ownership contracts.
package asof

// Observation describes one delivered version of an event on a normalized clock.
// It carries evidence coordinates only; source and payload identity are external.
//
// Implementation:
//   - The caller appends each delivery in strict delivery-key order.
//   - Join admits the clocks and compares event/revision/availability independently of Valid.
//   - The selected original index refers back to the caller's matching payload row.
//
// Behavior highlights:
//   - 0 <= EventNS <= AvailableNS; every uint64 revision is permitted.
//   - Valid affects classification, not the winner key.
//
// Determinism:
//   - Delivery key is (AvailableNS, EventNS, Revision), strictly increasing.
//
// Complexity:
//   - O(1) storage and O(1) key comparisons per record.
//
// Notes:
//   - Identical event/revision re-deliveries must carry identical validity and payload;
//     the library cannot verify external payload identity.
//   - All fields are scalar; the zero value is a legal invalid observation at zero.
//
// AI-Hints:
//   - Use a distinct logical availability if intra-tick publication order is unknown.
//   - Do not overwrite prior rows when a source publishes a correction.
type Observation struct {
	// EventNS is the nonnegative time of the measured event, not its ingestion time.
	// It is the primary winner key and the origin of event-age subtraction.
	EventNS int64

	// AvailableNS is when this particular delivery became usable, in nanoseconds.
	// It must be >= EventNS; equality is legal and eligibility is inclusive.
	AvailableNS int64

	// Revision orders versions of the same event over the entire uint64 domain.
	// A lower revision delivered later cannot displace a higher revision.
	Revision uint64

	// Valid describes the delivered version, not the existence of a row.
	// A false winning version blocks earlier versions even when its age is stale.
	Valid bool
}

// Query specifies a decision on the same normalized clock as observations.
// Equal decision times are legal and must yield identical complete evidence.
//
// Implementation:
//   - Join validates the entire query sequence before allocating result cells.
//   - DecisionNS gates the eligible delivery prefix and defines the age endpoint.
//
// Behavior highlights:
//   - DecisionNS must be nonnegative; the zero value queries time zero.
//
// Determinism:
//   - Queries retain input-index order and must not decrease by DecisionNS.
//
// Notes:
//   - A query has no payload, session identity or hidden wall-clock dependency.
//   - A scalar query costs O(1) storage; it never implies independent rescanning.
//
// AI-Hints:
//   - Pass a chronological batch to Join instead of sorting the output or calling JoinAt in a loop.
//   - Do not pass a label horizon or source event time as a decision cutoff.
type Query struct {
	// DecisionNS is the normalized inclusive availability cutoff in nanoseconds.
	// The caller establishes ordering within this timestamp before issuing the decision.
	DecisionNS int64
}

// Options fixes the freshness policy and resource admission limits.
// No defaults are inferred; zero age requires exact event-time freshness.
//
// Implementation:
//   - Validate all fields in declaration order before checking input lengths.
//   - Enforce count limits and representable output bytes before allocating Matches.
//   - Use the fixed age policy only after selecting the winning evidence.
//
// Behavior highlights:
//   - Both count limits are positive and inclusive; MaxAgeNS is nonnegative.
//
// Errors:
//   - ErrOptions for invalid fields; ErrBudget when admitted lengths exceed limits.
//
// Notes:
//   - Configuration is copied by value. The all-zero policy is invalid.
//   - Checking the policy is O(1); it does not reserve memory or examine payloads.
//   - MaxAgeNS=MaxInt64 admits every representable event age, but cannot make
//     missing or invalid evidence Ready.
//
// AI-Hints:
//   - MaxAgeNS=0 does not disable freshness checks.
type Options struct {
	// MaxAgeNS bounds event age inclusively in nanoseconds, with zero meaning exact time.
	MaxAgeNS int64

	// MaxObservations is a strictly positive inclusive admission limit on every row,
	// including deliveries after the final decision and losing revisions.
	MaxObservations int

	// MaxQueries is a strictly positive inclusive admission limit on the number
	// of output cells, including repeated and Missing queries.
	MaxQueries int
}

// Status classifies the selected evidence independently of its numeric payload.
// Zero is unclassified and is never emitted by a successful Join.
//
// Implementation:
//   - Select a winner without inspecting Valid or the freshness bound.
//   - Classify absence first, invalidity second, and stale age third.
//   - Preserve the selected evidence for every classification except Missing.
//
// Behavior highlights:
//   - Classification order is Missing, Invalid, Stale, then Ready.
//
// Notes:
//   - Only Ready authorizes consuming the caller's payload under this policy.
//   - Status occupies one byte and classification is O(1) per query.
//
// AI-Hints:
//   - Status zero is not Missing; distinguish an uninitialized Match from a published cell.
//   - A Ready measurement may contain a legitimate numeric zero.
type Status uint8

const (
	// Missing means no observation was available at the decision cutoff.
	// Index is -1 and AgeNS is zero, with no payload to read.
	Missing Status = 1
	// Invalid means the selected version is invalid, regardless of its age.
	// Its index and age remain available for diagnostics, not fallback.
	Invalid Status = 2
	// Stale means the winning valid version exceeds the inclusive age bound.
	// Its original index and actual age remain available for diagnostics.
	Stale Status = 3
	// Ready means the selected valid version satisfies the freshness policy.
	// It identifies evidence, not a guarantee of execution or source accuracy.
	Ready Status = 4
)

const (
	missingIndex         = -1  // No eligible evidence in the prefix.
	contextCheckInterval = 256 // Maximum logical work between polls in each loop.
)

// Match is one decision's evidence and classification.
// Index refers to the original observation slice; AgeNS is exact nanoseconds.
//
// Implementation:
//   - Capture the original winning index and exact event age after complete prefix selection.
//   - Classify the winner or publish the explicit Missing marker.
//   - Return scalar values so a retrieved match cannot alias a result cell.
//
// Behavior highlights:
//   - Missing alone uses index -1 and age zero; Invalid and Stale retain evidence.
//
// Notes:
//   - Fields are scalars; the zero value is not a classified Join output.
//   - A match costs O(1) storage and does not retain the source slice.
//
// AI-Hints:
//   - Gate payload access on Status == Ready, never merely on Index >= 0.
type Match struct {
	// Index is the original observation position, or -1 exclusively for Missing.
	// Do not use it with a filtered, re-sorted, or independently reconstructed payload slice.
	Index int

	// Status is the published classification; it alone distinguishes payload admission.
	Status Status

	// AgeNS is DecisionNS minus the winning EventNS; it is zero for Missing.
	// A zero age does not distinguish Missing from Ready or Invalid.
	AgeNS int64
}

// JoinResult owns the complete alignment for a successful call.
// Matches contains one cell per query; Consumed counts the eligible delivery prefix.
//
// Implementation:
//   - Allocate one match slice after full admission.
//   - Fill one cell per query in its original position and track the monotonic cursor.
//   - Publish only after the final successful context poll; retain no input references.
//
// Behavior highlights:
//   - Consumed includes losing revisions; it is not a validation count.
//
// Determinism:
//   - Match order is the original query order; Consumed is the prefix length at the last cutoff.
//
// Complexity:
//   - O(q) retained storage for q queries; At and IsNil are O(1).
//
// Notes:
//   - Matches is detached, non-nil on success, and caller-owned. Parallel reads
//     are safe without concurrent mutation; no input memory is retained.
//   - Copying this struct by value aliases Matches; copy the slice for independent writes.
//
// Nilability:
//   - At and IsNil are safe on nil receivers. An allocated zero value has no
//     matches but is not nil. IsNil is a pointer-presence check, not validation.
//
// AI-Hints:
//   - Preserve the original source index and session when persisting evidence.
type JoinResult struct {
	// Matches holds exactly one scalar cell per query in input order. It is non-nil
	// on every successful call, including when the query slice is empty.
	Matches []Match

	// Consumed counts all rows eligible at the last decision, including losing and
	// invalid rows; zero for empty queries. It is not a count of ready cells.
	Consumed int
}

// At retrieves a value copy of the match at the original query index.
// Missing is an existing match, not a failed lookup.
// Implementation:
//   - Check receiver and index bounds, then copy the scalar match.
//
// Behavior highlights:
//   - The lookup boolean describes position existence, not readiness.
//
// Inputs:
//   - i: zero-based query index.
//
// Returns:
//   - Match, bool: zero value and false for nil or out-of-range; otherwise copy, true.
//
// Errors:
//   - None; no sentinel is needed for a failed positional lookup.
//
// Determinism:
//   - Direct indexed lookup, with no mutation or secondary scan.
//
// Complexity:
//   - Time O(1), space O(1).
//
// Notes:
//   - Concurrent writes to Matches are unsupported.
//
// AI-Hints:
//   - Check both the lookup boolean and Status before accessing a payload.
func (r *JoinResult) At(i int) (Match, bool) {
	if r == nil || i < 0 || i >= len(r.Matches) {
		return Match{}, false // No existing cell; status zero is not Missing.
	}
	return r.Matches[i], true // Copy the record; no pointer aliases result storage.
}

// IsNil reports whether the JoinResult pointer is absent, including typed nils.
// It structurally implements the core.Nilable method set without importing core.
//
// Implementation:
//   - Stage 1: Compare the receiver with nil without dereferencing it.
//   - Stage 2: Return the pointer-presence classification directly.
//
// Behavior highlights:
//   - An allocated zero-value or successful empty result is not nil.
//
// Inputs:
//   - r: possibly nil *JoinResult, including one stored in an interface.
//
// Returns:
//   - bool: true exactly when r == nil.
//
// Errors:
//   - None; nil receivers are supported without allocation.
//
// Determinism:
//   - Pure pointer comparison, independent of Matches, Consumed, or Status.
//
// Complexity:
//   - Time O(1), space O(1).
//
// Notes:
//   - Does not validate caller-mutated result fields or establish readiness.
//
// AI-Hints:
//   - Use IsNil for pointer presence, At for cell existence, and Status for readiness.
//   - Never replace this check with reflection or a test of len(Matches).
func (r *JoinResult) IsNil() bool {
	return r == nil
}
