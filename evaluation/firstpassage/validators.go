// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

import "context"

// validateWindow establishes ordering before unsigned distance and divisibility.
func validateWindow(w Window) error {
	if w.Origin >= w.End || w.Step <= 0 || w.AsOf < w.Origin {
		return ErrWindow
	}
	if distance(w.End, w.Origin)%uint64(w.Step) != 0 {
		return ErrWindow
	}
	return nil
}

// validateRows checks every row, including suffixes beyond an early witness.
// Error precedence is grid, order, time, mask at each original index.
func validateRows(ctx context.Context, rows []Observation, w Window) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	prev := w.Origin
	for i, o := range rows {
		// Poll before each block of bounded logical work.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Signed range checks precede unsigned arithmetic.
		if o.At <= w.Origin || o.At > w.End || distance(o.At, w.Origin)%uint64(w.Step) != 0 {
			return rowError(i, ErrGrid)
		}
		if o.At <= prev {
			return rowError(i, ErrOrder)
		}
		// KnownAt need not be monotonic; future rows are malformed, not pending.
		if o.KnownAt < o.At || o.KnownAt > w.AsOf {
			return rowError(i, ErrTime)
		}
		if !o.Valid && (o.Target || o.Stop) {
			return rowError(i, ErrMask)
		}
		prev = o.At
	}
	return nil
}
