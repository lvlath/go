// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines chronological scanning and bounded event publication.
// This file owns the common batch kernel; callers choose when to commit its final state.
package cusum

import "context"

const (
	// pollInterval bounds the number of logical rows between context checks.
	pollInterval = 256

	// eventPayloadBytes bounds Event storage on supported Go architectures, including padding.
	// It is conservative on architectures that use a smaller int64 alignment.
	eventPayloadBytes = 24

	// maxEvents keeps the maximum event payload within the host signed int range.
	// It does not promise physical memory availability or account for allocator overhead.
	maxEvents = int(^uint(0)>>1) / eventPayloadBytes
)

// detect scans already admitted chronological rows from a private stream copy.
// Both fresh analysis and atomic chunk ingestion use exactly the same transition.
//
// Implementation:
//   - Stage 1: Initialize an empty non-nil output without reserving len(x) events.
//   - Stage 2: Poll cancellation, consume each slot, and collect only actual crossings.
//   - Stage 3: Check cancellation once more and publish events with the final state.
//
// Inputs: active ctx, read-only x/valid with matching shape, configured stream value.
// Returns: detached Result by value; zero Result on any error, never a partial prefix.
// Errors: context error, ErrValue, ErrRange from step, or output capacity ErrRange.
// Determinism: ascending local rows and absolute state indices; no sorting or resampling.
// Complexity: Time O(n) amortized, Space O(e+1), including geometric output growth.
// AI-Hints: Do not allocate len(x) events for a quiet stream or bypass the final context check.
func detect(ctx context.Context, x []float64, valid []bool, s Stream) (Result, error) {
	out := []Event{} // Successful silence retains a non-nil empty slice without heap allocation.
	for i, v := range x {
		if i != 0 && i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err // Discard the private state and already collected events.
			}
		}
		e, ok, err := s.step(v, valid == nil || valid[i]) // The admitted mask cannot be out of bounds.
		if err != nil {
			return Result{}, err // Preserve row precedence and the original indexed diagnostic.
		}
		if ok {
			if len(out) == maxEvents {
				return Result{}, ErrRange // Reject before exceeding the portable allocation bound.
			}
			out = appendEvent(out, e) // Grow only when a signal exists.
		}
	}
	if err := ctx.Err(); err != nil {
		return Result{}, err // Includes empty input and a cancellation after the last row.
	}
	return Result{Events: out, Final: s.state}, nil // No reference to the input or live receiver escapes.
}

// appendEvent grows the caller-owned event buffer geometrically when full.
// The caller must establish len(out) < maxEvents before entry; doubling is then int-safe.
// Complexity: amortized Time O(1), worst-case Time O(e) on growth, Space O(e) output storage.
// AI-Hints: Do not preallocate by input length; event density can be zero over long histories.
func appendEvent(out []Event, e Event) []Event {
	if len(out) == cap(out) {
		capacity := min(maxEvents, max(1, 2*cap(out))) // The payload cap also bounds the doubled element count.
		grown := make([]Event, len(out), capacity)     // Allocate only the required geometric capacity.
		copy(grown, out)                               // Preserve ascending absolute event order and exact score bits.
		out = grown                                    // Release the old backing array after copying.
	}
	return append(out, e) // Capacity is sufficient after admission and optional growth.
}
