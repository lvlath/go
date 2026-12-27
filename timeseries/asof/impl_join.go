// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This file implements the canonical causal prefix-maximum kernel.
package asof

import "context"

// joinValidated scans each eligible observation once after complete admission.
// The best index maximizes the winner key over observations[:cursor], including
// invalid rows. Nondecreasing decisions make the consumed prefix monotonic.
// Time O(n+q), working space O(1) beyond the detached O(q) result.
func joinValidated(ctx context.Context, observations []Observation, queries []Query, maxAge int64) (*JoinResult, error) {
	// Allocate exactly one detached result buffer after all admission phases.
	matches := make([]Match, len(queries))
	cursor, best := 0, missingIndex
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
		status := Ready
		if !observations[best].Valid {
			status = Invalid // Invalid overrides stale; no fallback to prior evidence.
		} else if age > maxAge {
			status = Stale // The inclusive boundary remains Ready.
		}
		matches[i] = Match{Index: best, Status: status, AgeNS: age}
	}
	// No partial result is published if cancellation is observed at the final gate.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	return &JoinResult{Matches: matches, Consumed: cursor}, nil
}
