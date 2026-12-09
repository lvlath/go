// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn contains the shared batch traversal and bounded ledger growth.
// Batch publication uses exactly the same transition as streaming.
package doubleturn

import (
	"context"
	"math"
)

// detect consumes a fully admitted series using the canonical streaming transition.
// It owns the sparse ledger and returns no partial result on cancellation or resource failure.
//
// Implementation:
//   - Stage 1: Prove whether the shortest possible confirmed triple and separation can fit the history.
//   - Stage 2: Traverse original indices, polling cancellation at bounded intervals and appending only emitted events.
//   - Stage 3: Check cancellation again before transferring the private ledger.
//
// Behavior highlights:
//   - No nested window growth for an impossible history; prior numeric validation is mandatory.
//   - A rejected transition and rejected ledger growth share one publication error gate.
//
// Inputs:
//   - ctx: active context; closes/valid: already admitted read-only history; s: new configured stream.
//
// Returns:
//   - Non-nil ledger on success; nil on any error.
//
// Errors:
//   - ctx.Err(), ErrRange or another error preserved from Push.
//
// Determinism:
//   - Original observation order and the same crossing-before-registration law as Stream.Push.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e), with a constant-space impossible-history path after admission.
//
// Notes:
//   - Three confirmations and a subsequent break need at least W+3 observations; max separation is n-W-1.
//
// AI-Hints:
//   - Do not skip full numeric admission merely because a history cannot contain a pattern.
func detect(ctx context.Context, closes []float64, valid []bool, s *Stream) ([]Event, error) {
	// A successful empty ledger owns no backing array. Never reserve n or W events.
	events := make([]Event, 0)
	// Three distinct confirmations and a later crossing require at least W+3 bars.
	// Compare differences instead of computing W+3, which may overflow.
	width := s.opts.Pivots.Left + s.opts.Pivots.Right + 1
	// The widest possible triple spans n-W-1 indices; avoid subtracting until
	// readiness has proved the difference nonnegative. Full admission already ran.
	if len(closes) < width || len(closes)-width < recentLimit || int64(len(closes)-width-1) < s.opts.MinSeparation {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return events, nil
	}
	for i, price := range closes {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Advance the original grid. A rejected Push always returns ok=false.
		event, ok, err := s.Push(price, valid == nil || valid[i])
		if ok {
			// Only successful crossings grow the private sparse ledger.
			events, err = appendEvent(events, event)
		}
		// A single publication gate handles both transition and ledger-admission errors.
		if err != nil {
			return nil, err
		}
	}
	// Final cancellation gate: no unpublished prefix escapes.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return events, nil
}

// appendEvent grows the private sparse ledger only when an actual crossing is emitted.
// The capacity policy bounds payload arithmetic before allocation rather than reserving by input length.
//
// Implementation:
//   - Stage 1: Admit the next event against the portable payload-count limit.
//   - Stage 2: Grow capacity geometrically within the admitted ceiling only when no spare slot remains.
//   - Stage 3: Append the detached event to the exclusively owned ledger.
//
// Behavior highlights:
//   - No reservation proportional to MaxWait, MaxSeparation or the total history.
//
// Inputs:
//   - events: private ledger with admitted capacity; event: confirmed detached crossing.
//
// Returns:
//   - Updated slice or nil on unrepresentable payload size.
//
// Errors:
//   - ErrRange when the next event would exceed the portable event-count ceiling.
//
// Determinism:
//   - Append order is the original chronological crossing order.
//
// Complexity:
//   - Time O(1) amortized per event, O(e) for a growth copy; Space O(e).
//
// Notes:
//   - The ceiling protects representability, not physical RAM availability or runtime OOM.
//
// AI-Hints:
//   - Do not remove the byte-payload check or double capacity without its proved bound.
func appendEvent(events []Event, event Event) ([]Event, error) {
	const limit = math.MaxInt / eventBytes // Divide before multiplying any untrusted count.
	if len(events) == limit {
		return nil, ErrRange
	}
	if len(events) == cap(events) {
		capacity := min(limit, max(1, cap(events)*2)) // cap<=MaxInt/eventBytes proves multiplication safe.
		grown := make([]Event, len(events), capacity) // Only admitted payload is reserved.
		copy(grown, events)                           // Preserve exact event bits and order.
		events = grown
	}
	return append(events, event), nil // Capacity for this actual crossing is now admitted.
}
