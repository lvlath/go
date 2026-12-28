// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage classifies one fully admitted episode.
// This file owns the uninterrupted evidence prefix and all six outcome transitions.
package firstpassage

import "context"

// scan consumes only the contiguous prefix of already admitted observations.
// Its pending accumulator always identifies the next expected tick and the maximum availability
// of the quiet confirmed prefix; an observed witness changes that accumulator exactly once.
// Implementation:
//   - Stage 1: Poll context and establish the empty-prefix Pending result at Origin+Step.
//   - Stage 2: Compare each admitted row to the expected tick; on equality consume its
//     availability, distinguish explicit loss, simultaneous/exclusive events and full timeout.
//   - Stage 3: Stop at the first decisive state or absent row and return the private accumulator.
//
// Behavior highlights:
//   - Availability of a loss or ambiguous witness is included; only valid observations increase
//     Confirmed. A suffix after an absent tick cannot advance either field.
//   - An event at End precedes Timeout. A successful but uncertain state is not an error.
//
// Inputs: usable ctx, read-only fully validated rows and admitted window.
// Returns: a detached value candidate; the facade still performs the final cancellation poll.
// Errors: ctx.Err at pass entry or a block boundary, with Result{} on cancellation.
// Determinism: original row order, fixed gap/loss/both/exclusive/end priority.
// Complexity: Time O(m+1), Space O(1) for m visited rows; total Evaluate still validates all n.
// Notes: no grid iteration without a row, no input mutation or calendar allocation.
// AI-Hints:
//   - Check a gap before including a later row's availability; a missing row has no evidence.
//   - Update KnownAt before checking Valid and events, but Confirmed only after Valid.
//   - Never set LabelValid for a simultaneous event or move the next tick beyond End.
func scan(ctx context.Context, rows []Observation, w Window) (Result, error) {
	// Stage 1: poll even if the slice is empty.
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	// A valid window guarantees at least one representable post-origin tick.
	// The empty prefix carries no witness index and is known at Origin.
	r := Result{Outcome: Pending, Index: missingIndex, At: nextTick(w.Origin, w), KnownAt: w.Origin}
	// Stage 2: scan admitted rows only; the accumulator is Pending until decisive evidence.
	for i, o := range rows {
		// Bound cancellation latency by a block of logical row work.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err
			}
		}
		// A gap ends the evidence prefix before any suffix availability is consumed.
		if o.At != r.At {
			break
		}
		// Include explicit loss or event evidence in the maximum before classification.
		// A delayed earlier quiet row may be known later than the decisive event.
		if o.KnownAt > r.KnownAt {
			r.KnownAt = o.KnownAt
		}
		// On a present decisive row, retain its original source index.
		r.Index = i
		// Explicit final loss has a witness but adds no jointly observed tick.
		if !o.Valid {
			r.Outcome = Censored
			break
		}
		// A jointly observed ambiguous tick is confirmed, unlike explicit loss.
		// This cannot overflow: at most len(rows) valid rows can be consumed.
		r.Confirmed++
		// Resolve both events before exclusive predicates; there is no stop priority.
		switch {
		case o.Target && o.Stop:
			// Both predicates are observed but their within-tick order is unavailable.
			r.Outcome = Ambiguous
		case o.Target:
			// The first exclusive target is a defined positive binary label.
			r.Outcome = TargetFirst
			r.LabelValid = true
			r.TargetWon = true
		case o.Stop:
			// The first exclusive stop defines a negative target-first label.
			r.Outcome = StopFirst
			r.LabelValid = true
		case o.At == w.End:
			// Only a fully observed quiet endpoint establishes a defined timeout.
			r.Outcome = Timeout
			r.LabelValid = true
		}
		// Never advance beyond a decisive tick, including MaxInt64 at End.
		if r.Outcome != Pending {
			break
		}
		// Nonfinal aligned tick: remaining distance is at least Step by divisibility.
		r.At = nextTick(o.At, w)
		// The pending candidate now refers to an expected coordinate, not the prior row.
		r.Index = missingIndex
	}
	// Stage 3: the accumulator is complete for the supplied evidence; the facade polls again.
	return r, nil
}
