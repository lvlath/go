// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines the single state-transition kernel shared by streaming and batch facades.
// This file owns absolute indexing, masked resets, rounded candidates, and the commit boundary.
package cusum

import (
	"fmt"
	"math"
)

// step consumes one chronological slot in an already configured stream.
// It computes both candidates before commit, so failure cannot change the saved index or sums.
//
// Implementation:
//   - Stage 1: Copy the state, reserve the next index locally, and isolate masked gaps.
//   - Stage 2: Admit the finite observation, normalize once, and compute both candidates.
//   - Stage 3: Reject non-finite results, select an event, reset both sums if needed, and commit.
//
// Inputs: configured receiver with admitted state, x in baseline units, valid mask flag.
// Returns: one detached event or zero Event on silence; errors preserve all state bits.
// Errors: ErrRange on exhausted index, infinite normalized value or infinite positive score;
// ErrValue on non-finite valid payload. Every failure reports the absolute slot.
// Determinism: validity gate before payload inspection; Up before Down after both range checks.
// Complexity: Time O(1), Space O(1); successful transition requires no heap allocation.
// AI-Hints: Do not publish one candidate before the other has passed its range check.
func (s *Stream) step(x float64, valid bool) (Event, bool, error) {
	// Stage 1: Prepare a candidate state without touching the receiver.
	st := s.state
	i := st.Next // This is the absolute event index, including previous gaps.
	if i == math.MaxInt64 {
		return Event{}, false, fmt.Errorf("cusum index %d: %w", i, ErrRange) // No further slot can be represented.
	}
	st.Next++ // Only the local copy advances until a successful commit.
	if !valid {
		st.Positive, st.Negative = 0, 0 // A gap terminates both cumulative histories.
		s.state = st                    // Commit the occupied slot without inspecting x at all.
		return Event{}, false, nil
	}

	// Stage 2: Admit one physical observation and calculate rounded candidates.
	if !finite(x) {
		return Event{}, false, fmt.Errorf("cusum index %d: %w", i, ErrValue) // Invalid valid-row data is not a gap.
	}
	z := normalize(x, st.Options) // Round the complete quotient, not its intermediate numerator.
	if !finite(z) {
		return Event{}, false, fmt.Errorf("cusum index %d normalization: %w", i, ErrRange)
	}
	p := accumulate(st.Positive, z, st.Options.Allowance)  // Upward evidence in scale units.
	n := accumulate(st.Negative, -z, st.Options.Allowance) // Downward evidence, stored as nonnegative magnitude.

	// Stage 3: Validate both outcomes before threshold checks and publication.
	if !finite(p) || !finite(n) {
		return Event{}, false, fmt.Errorf("cusum index %d accumulator: %w", i, ErrRange) // Do not saturate the score.
	}
	e, ok := crossing(i, p, n, st.Options.Threshold) // Select at most one event from rounded candidates.
	if ok {
		p, n = 0, 0 // Both sides must reset, not only the triggering side.
	}
	st.Positive, st.Negative = p, n // Silent candidates are strictly below Threshold.
	s.state = st                    // The only non-gap commit point.
	return e, ok, nil
}

// crossing compares finite rounded candidates in canonical Up-then-Down order.
// Equality triggers; the returned Score is the pre-reset magnitude, never the saved zero.
// Inputs: absolute i, nonnegative candidates p/n, admitted positive h.
// Returns: one event or zero Event and false. No mutation or errors.
// Complexity: Time O(1), Space O(1).
// AI-Hints: Do not use strict > or a tolerance; the public boundary is inclusive >=.
func crossing(i int64, p, n, h float64) (Event, bool) {
	if p >= h {
		return Event{Index: i, Side: Up, Score: p}, true // Canonical first comparison.
	}
	if n >= h {
		return Event{Index: i, Side: Down, Score: n}, true // Evaluated only if Up did not cross.
	}
	return Event{}, false // No crossing is distinct from a zero-valued score or missing row.
}
