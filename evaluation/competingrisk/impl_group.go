// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk prepares a deterministic stream of tied observation groups.
// This file owns private storage and integer aggregation, not probability mathematics.
package competingrisk

import (
	"cmp"
	"context"
	"slices"
)

// prepare copies, sorts and counts distinct durations in the admitted cohort.
// The private copy protects caller order and exact output sizing avoids tie-heavy retention.
// Implementation: chunked copy, standard sort by duration, one scan for distinct times.
// Inputs: usable ctx and nonempty validated rows whose payload has passed admission.
// Returns: private ordered rows and positive unique count; nil, zero, error on cancellation.
// Determinism: equal durations need no stable sort because grouping uses integer counts.
// Complexity: Time O(n log n), Space O(n) including the copy and sorting stack.
// Notes: cancellation cannot interrupt the standard sort itself.
// AI-Hints: sorting the input in place would violate ownership and original-row diagnostics.
func prepare(ctx context.Context, rows []Subject) ([]Subject, int, error) {
	// Allocate only after complete public admission; copy in bounded chunks.
	ordered := make([]Subject, len(rows))
	for i := 0; i < len(rows); i += pollInterval {
		// Poll before each chunk, including the first.
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		// Clamp the last chunk to the source length; admitted n bounds index addition.
		end := min(i+pollInterval, len(rows))
		copy(ordered[i:end], rows[i:end])
	}
	// Bracket the non-interruptible standard sort with explicit checkpoints.
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	slices.SortFunc(ordered, func(a, b Subject) int {
		// Comparison, not subtraction, supports the entire nonnegative int64 domain.
		return cmp.Compare(a.Duration, b.Duration)
	})
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	// The first admitted row starts the first group; count subsequent boundaries.
	m := 1
	for i := 1; i < len(ordered); i++ {
		if err := poll(ctx, i); err != nil {
			return nil, 0, err
		}
		if ordered[i].Duration != ordered[i-1].Duration {
			m++
		}
	}
	return ordered, m, nil
}

// group counts the maximal consecutive run of a single duration.
// Counts describe observations before the probability transition, including censors.
// Inputs: usable ctx, sorted admitted rows and start within the source slice.
// Returns: a counts-only Point and next cursor; zero values and error on failure.
// Errors: context error, or ErrNumeric for an unexpected internal cause.
// Determinism: ascending index; all tied rows contribute exactly once, without cause priority.
// Complexity: Time O(k) for k rows in the group, Space O(1); n bounds each counter.
// AI-Hints: do not poll only at group boundaries; one tied group can contain the entire cohort.
func group(ctx context.Context, rows []Subject, start int) (Point, int, error) {
	// Anchor the group on its first sorted coordinate.
	p := Point{Time: rows[start].Duration}
	i := start
	for ; i < len(rows) && rows[i].Duration == p.Time; i++ {
		// Absolute indices guarantee at most pollInterval rows between checks.
		if err := poll(ctx, i); err != nil {
			return Point{}, 0, err
		}
		// Each admitted subject has exactly one cause; counters cannot exceed n.
		switch rows[i].Cause {
		case First:
			p.FirstCount++
		case Second:
			p.SecondCount++
		case Censor:
			p.Censored++
		default:
			return Point{}, 0, ErrNumeric
		}
	}
	// The next cursor is the first row of the next group, or the source length.
	return p, i, nil
}
