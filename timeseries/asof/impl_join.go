// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof selects maximum eligible evidence without rescanning history.
// This file implements the canonical causal prefix-maximum kernel.
package asof

import "context"

// joinValidated scans each eligible observation once after complete admission.
// The best index maximizes the winner key over observations[:cursor], including
// invalid rows. Nondecreasing decisions make the consumed prefix monotonic.
//
// Implementation:
//   - Stage 1: Allocate one result slice and initialize an absent winner.
//   - Stage 2: Extend the eligible prefix once, comparing only the running maximum.
//   - Stage 3: Classify each winner and publish after a final cancellation check.
//
// Inputs:
//   - ctx: admitted context, polled separately in the delivery and decision loops.
//   - observations, queries: fully validated, borrowed and read-only input slices.
//   - maxAge: validated inclusive event-age bound, in nanoseconds.
//
// Returns:
//   - *JoinResult: detached scalar matches and the final eligible prefix length.
//   - error: context error/cause with nil result if any poll observes cancellation.
//
// Determinism:
//   - At each emission, best is the maximum winner key in observations[:cursor].
//   - Equal event/revision keys can replace the prior winner only because the
//     validated delivery order proves the new availability is strictly later.
//
// Complexity:
//   - Time O(n+q), working space O(1) beyond the detached O(q) result.
//   - Each cursor increment consumes one row globally; each query emits one cell.
//
// AI-Hints:
//   - Do not reuse this kernel for unvalidated input; the tie and subtraction proofs
//     depend on admission. Never discard invalid winners or reinitialize best per query.
func joinValidated(ctx context.Context, observations []Observation, queries []Query, maxAge int64) (*JoinResult, error) {
	// Allocate exactly one detached result buffer after all admission phases.
	matches := make([]Match, len(queries))
	// The cursor is the exclusive eligible prefix boundary; best starts absent.
	cursor, best := 0, missingIndex
	// Nondecreasing cutoffs ensure eligibility only expands, never contracts.
	for i, q := range queries {
		// Poll the outer loop even when no new observations are consumed.
		if i%contextCheckInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return nil, err
			}
		}
		// Exhaust the eligible prefix, including the entire equal-time batch.
		for cursor < len(observations) && observations[cursor].AvailableNS <= q.DecisionNS {
			// A single query can consume a long prefix; poll independently.
			if cursor%contextCheckInterval == 0 {
				if err := checkContext(ctx); err != nil {
					return nil, err
				}
			}
			// Under strict delivery order, equal event and revision imply a later
			// availability. Thus >= revision implements the final tie-break too.
			candidate := observations[cursor]
			if best == missingIndex || candidate.EventNS > observations[best].EventNS ||
				(candidate.EventNS == observations[best].EventNS && candidate.Revision >= observations[best].Revision) {
				best = cursor // Preserve the original index even for invalid winners.
			}
			cursor++ // Every eligible delivery contributes to Consumed exactly once.
		}
		if best == missingIndex {
			matches[i] = Match{Index: missingIndex, Status: Missing}
			continue // Missing has no event age or payload index.
		}
		// Admission proves 0 <= event <= availability <= decision, so subtraction fits.
		age := q.DecisionNS - observations[best].EventNS
		// Default to a valid fresh winner; classification overrides only in priority order.
		status := Ready
		if !observations[best].Valid {
			status = Invalid // Invalid overrides stale; no fallback to prior evidence.
		} else if age > maxAge {
			status = Stale // The inclusive boundary remains Ready.
		}
		// Preserve evidence even if the caller must withhold its payload.
		matches[i] = Match{Index: best, Status: status, AgeNS: age}
	}
	// No partial result is published if cancellation is observed at the final gate.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Publish the detached artifact and the final cursor, not the admission scan length.
	return &JoinResult{Matches: matches, Consumed: cursor}, nil
}
