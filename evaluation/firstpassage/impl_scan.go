// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

import "context"

// scan consumes only a contiguous prefix of already validated rows.
// The pending accumulator always points to the next expected tick and carries
// the maximum availability of the confirmed prefix. No theoretical grid is built.
func scan(ctx context.Context, rows []Observation, w Window) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	// A valid window guarantees at least one representable post-origin tick.
	r := Result{Outcome: Pending, Index: missingIndex, At: nextTick(w.Origin, w), KnownAt: w.Origin}
	for i, o := range rows {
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
		if o.KnownAt > r.KnownAt {
			r.KnownAt = o.KnownAt
		}
		r.Index = i
		if !o.Valid {
			r.Outcome = Censored
			break
		}
		// A jointly observed ambiguous tick is confirmed, unlike explicit loss.
		r.Confirmed++
		switch {
		case o.Target && o.Stop:
			r.Outcome = Ambiguous
		case o.Target:
			r.Outcome = TargetFirst
			r.LabelValid = true
			r.TargetWon = true
		case o.Stop:
			r.Outcome = StopFirst
			r.LabelValid = true
		case o.At == w.End:
			r.Outcome = Timeout
			r.LabelValid = true
		}
		if r.Outcome != Pending {
			break
		}
		// Nonfinal aligned tick: remaining distance is at least Step by divisibility.
		r.At = nextTick(o.At, w)
		r.Index = missingIndex
	}
	return r, nil
}
