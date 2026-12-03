// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines batch traversal over the canonical state transition.
// This file owns cancellation-aware event accumulation and checked output growth.
package pivots

import "context"

// detect scans a fully admitted history using the same transition as Stream.Push.
// An impossible window returns a non-nil empty result without allocating ring storage.
//
// Implementation:
//   - Stage 1: eliminate the all-warm-up case after complete numeric admission.
//   - Stage 2: feed observations in original order, polling each logical block.
//   - Stage 3: append only confirmed events, then check context before publication.
//
// Inputs: validated ctx, x, valid, opts and derived width; slices are read-only.
// Returns: owning event slice on success; nil on any range or cancellation error.
// Errors: ErrRange for unrepresentable payloads; ctx.Err() at polling boundaries.
// Determinism: increasing KnownAt; no sorting or independent batch arithmetic.
// Complexity: Time O(n+e), Space O(min(W,n)) working plus O(e) output.
// Notes: validation already checked every value and the final context boundary.
// AI-Hints: do not move the short-window test before validateHistory.
func detect(ctx context.Context, x []float64, valid []bool, opts Options, width int) ([]Event, error) {
	out := make([]Event, 0) // The successful empty result is distinct from nil on failure.
	if len(x) < width {
		return out, nil // No complete window can exist, even without any masked data.
	}

	// Only this private stream is mutated. Slice indices fit int64, and every value is admitted.
	s := Stream{opts: opts, width: width}
	limit := len(x) - width + 1 // At most one event for each complete candidate window.
	// All failures in the traversal converge at one unpublished-result boundary.
	var err error
	for i, v := range x {
		if i%pollInterval == 0 {
			err = ctx.Err() // Cancellation at a block boundary precedes computation.
		}
		if err == nil {
			var event Event
			var ok bool
			// The shared kernel advances the original grid and never emits on failure.
			event, ok, err = s.accept(v, valid == nil || valid[i])
			if err == nil && ok {
				out, err = appendEvent(out, event, limit) // Admit output growth only for actual events.
			}
		}
		if err != nil {
			return nil, err // Cancellation, storage or output admission: no partial publication.
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// appendEvent admits and grows the unpublished ledger only when its capacity is exhausted.
// It bounds actual requested bytes rather than reserving every possible event slot.
//
// Implementation:
//   - Stage 1: reuse capacity or admit one geometric growth step.
//   - Stage 2: allocate and copy the retained prefix if growth is necessary.
//   - Stage 3: append the confirmed event at the next chronological offset.
//
// Inputs: out is exclusively owned, event is confirmed, limit bounds all possible events.
// Returns: updated slice, or nil and ErrRange before allocation on failed admission.
// Determinism: event insertion follows confirmation order.
// Complexity: amortized O(1) time, O(e) worst-case growth; O(e) output storage.
// AI-Hints: using append on a full slice without a checked growth plan bypasses payload admission.
func appendEvent(out []Event, event Event, limit int) ([]Event, error) {
	if len(out) == cap(out) {
		capacity, err := plannedCapacity(cap(out), len(out)+1, limit, eventBytes)
		if err != nil {
			return nil, err
		}
		grown := make([]Event, len(out), capacity)
		copy(grown, out)
		out = grown
	}
	return append(out, event), nil // Capacity is sufficient; append cannot grow implicitly.
}
