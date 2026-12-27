// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This file defines the scalar evidence carriers and their ownership contracts.
package asof

// Observation describes one delivered version of an event on a normalized clock.
// It carries evidence coordinates only; source and payload identity are external.
// Behavior highlights:
//   - 0 <= EventNS <= AvailableNS; every uint64 revision is permitted.
//   - Valid affects classification, not the winner key.
//
// Determinism:
//   - Delivery key is (AvailableNS, EventNS, Revision), strictly increasing.
//
// Notes:
//   - All fields are scalar; the zero value is a legal invalid observation at zero.
//
// AI-Hints:
//   - Use a distinct logical availability if intra-tick publication order is unknown.
//   - Do not overwrite prior rows when a source publishes a correction.
type Observation struct {
	EventNS     int64  // Original event time, nanoseconds.
	AvailableNS int64  // Time this delivery became available, nanoseconds.
	Revision    uint64 // Revision precedence within the event; higher wins.
	Valid       bool   // Whether the winning version may be consumed.
}

// Query specifies a decision on the same normalized clock as observations.
// Equal decision times are legal and must yield identical complete evidence.
// Behavior highlights:
//   - DecisionNS must be nonnegative; the zero value queries time zero.
//
// Determinism:
//   - Queries retain input-index order and must not decrease by DecisionNS.
//
// Notes:
//   - A query has no payload, session identity or hidden wall-clock dependency.
type Query struct {
	DecisionNS int64 // Inclusive availability cutoff, nanoseconds.
}

// Options fixes the freshness policy and resource admission limits.
// No defaults are inferred; zero age requires exact event-time freshness.
// Behavior highlights:
//   - Both count limits are positive and inclusive; MaxAgeNS is nonnegative.
//
// Errors:
//   - ErrOptions for invalid fields; ErrBudget when admitted lengths exceed limits.
//
// Notes:
//   - Configuration is copied by value. The all-zero policy is invalid.
//
// AI-Hints:
//   - MaxAgeNS=0 does not disable freshness checks.
type Options struct {
	MaxAgeNS        int64 // Inclusive maximum event age, nanoseconds.
	MaxObservations int   // Positive observation count limit.
	MaxQueries      int   // Positive query count limit.
}

// Status classifies the selected evidence independently of its numeric payload.
// Zero is unclassified and is never emitted by a successful Join.
// Behavior highlights:
//   - Classification order is Missing, Invalid, Stale, then Ready.
//
// Notes:
//   - Only Ready authorizes consuming the caller's payload under this policy.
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
// Behavior highlights:
//   - Missing alone uses index -1 and age zero; Invalid and Stale retain evidence.
//
// Notes:
//   - Fields are scalars; the zero value is not a classified Join output.
//
// AI-Hints:
//   - Gate payload access on Status == Ready, never merely on Index >= 0.
type Match struct {
	Index  int    // Original observation index or -1 for Missing.
	Status Status // One of the four operational classifications on success.
	AgeNS  int64  // DecisionNS minus selected EventNS, or zero for Missing.
}

// JoinResult owns the complete alignment for a successful call.
// Matches contains one cell per query; Consumed counts the eligible delivery prefix.
// Behavior highlights:
//   - Consumed includes losing revisions; it is not a validation count.
//
// Notes:
//   - Matches is detached, non-nil on success, and caller-owned. Parallel reads
//     are safe without concurrent mutation; no input memory is retained.
//
// Nilability:
//   - At is safe on nil and zero-value receivers. Zero value has no matches.
//
// AI-Hints:
//   - Preserve the original source index and session when persisting evidence.
type JoinResult struct {
	Matches  []Match // Query-index-aligned, detached output.
	Consumed int     // Number of deliveries eligible at the last query; zero if none.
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
