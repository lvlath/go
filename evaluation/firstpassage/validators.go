// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage admits structurally valid sampled episodes.
// This file fixes window validation, row error priority and complete suffix admission.
package firstpassage

import "context"

// validateWindow proves that the requested episode has a finite, nonempty lattice.
// It prepares exact unsigned coordinates only after checking signed time ordering.
// Implementation:
//   - Stage 1: Check Origin<End, Step>0 and AsOf>=Origin.
//   - Stage 2: Compute the unsigned distance from Origin to End and test divisibility.
//   - Stage 3: Return the cached origin residue and step for all subsequent row checks.
//
// Behavior highlights: no signed subtraction of endpoints or calendar-sized allocation.
// Inputs: w, a value-copy window with all coordinates in the same signed integer unit.
// Returns: an admitted grid or its zero value on failure.
// Errors: ErrWindow for any failed endpoint, spacing, cutoff or divisibility check.
// Determinism: signed range checks precede the modular arithmetic.
// Complexity: Time O(1), Space O(1).
// Notes: AsOf may exceed End; the grid may contain MaxUint64 theoretical ticks.
// AI-Hints: never reject a window merely because End-Origin exceeds MaxInt64.
func validateWindow(w Window) (grid, error) {
	// Reject invalid signs/order before computing a residue or taking a remainder.
	if w.Origin >= w.End || w.Step <= 0 || w.AsOf < w.Origin {
		return grid{}, ErrWindow
	}
	// Cache the exact modular origin and the positive spacing once.
	g := grid{origin: unsignedBits(w.Origin), step: unsignedBits(w.Step)}
	// The signed order makes this unsigned difference the full mathematical distance.
	if (unsignedBits(w.End)-g.origin)%g.step != 0 {
		return grid{}, ErrWindow
	}
	// The valid lattice needs neither a materialized calendar nor an exclusive endpoint.
	return g, nil
}

// validateRows checks every supplied observation before any witness is selected.
// Structural errors in a suffix remain errors even if an earlier outcome is decisive.
// Implementation:
//   - Stage 1: Poll context and initialize the previous coordinate to Origin.
//   - Stage 2: Scan all rows, polling at 256-row block boundaries; check grid, order,
//     availability and mask in that exact order at each index.
//   - Stage 3: Return only after the entire supplied slice has been admitted.
//
// Behavior highlights: sparse rows and nonmonotone KnownAt are valid; sorting is forbidden.
// Inputs: usable ctx, read-only rows, and the corresponding admitted window and grid.
// Returns: nil only after all supplied rows have passed admission.
// Errors: ctx.Err or ErrGrid, ErrOrder, ErrTime, ErrMask wrapped with the original index.
// Determinism: first malformed row wins, using the fixed within-row priority.
// Complexity: Time O(n+1), Space O(1); no output or input copy is allocated.
// Notes: the next pass checks context again before consuming evidence.
// AI-Hints: do not return early on Target, Stop, a gap or explicit loss during validation.
func validateRows(ctx context.Context, rows []Observation, w Window, g grid) error {
	// Check cancellation at pass entry, including empty input.
	if err := ctx.Err(); err != nil {
		return err
	}
	// Anchor strict source order at the excluded origin.
	prev := w.Origin
	for i, o := range rows {
		// Poll before each bounded block of work, including index zero.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Reject off-grid or out-of-range coordinates before any other row defect.
		if !g.contains(o.At, w) {
			return rowError(i, ErrGrid)
		}
		// Duplicate or descending ticks would make witness identity ambiguous.
		if o.At <= prev {
			return rowError(i, ErrOrder)
		}
		// A row cannot be available before it occurs or after the declared snapshot.
		// Different rows may become known out of chronological order.
		if o.KnownAt < o.At || o.KnownAt > w.AsOf {
			return rowError(i, ErrTime)
		}
		// A final-loss assertion cannot also claim either observed event.
		if !o.Valid && (o.Target || o.Stop) {
			return rowError(i, ErrMask)
		}
		// Advance the order anchor only after all checks for this row succeeded.
		prev = o.At
	}
	// Complete admission, including every supplied suffix row.
	return nil
}
