// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv computes trailing statistics without storing a second return history.
// This file owns the causal segment and rolling-window transitions.
package rv

import "context"

// computeWindows scans a completely admitted grid and builds private output points.
// It uses original input indices for departing observations rather than allocating by W.
// Implementation:
//   - Stage 1: allocate exactly one point per row and initialize local exact scratch.
//   - Stage 2: apply reset/gap, remove departing terms, add current terms and update Count.
//   - Stage 3: publish ready fields into private points; abandon the slice on any error.
//
// Behavior highlights: if W>n, no complete window can occur and arithmetic is skipped.
// Inputs: active context, fully admitted read-only rows and explicit options.
// Returns: complete private point slice or nil and error; final commit belongs to Compute.
// Errors: context cancellation or wrapped publication ErrOverflow.
// Determinism: original row order; old square and old left pair leave before new terms enter.
// Complexity: O(n) bounded-width time and O(n) output plus constant-width scratch.
// Notes:
//   - Count is the segment length saturated at W; it is not a lifetime counter.
//   - At every ready row A contains W squares and C contains W-1 internal pairs.
//   - A previous full window can be read from the original admitted input, which
//     stays borrowed until Compute completes; no row-sized scratch copy is needed.
//
// AI-Hints: Reset and Gap must clear Count before any i-Window access.
func computeWindows(ctx context.Context, rows []Observation, opts Options) ([]Point, error) {
	// Admission already proved the output count and payload representable.
	points := make([]Point, len(rows))
	var state exactWindow
	var pub publisher
	count := 0
	// If no complete window can exist, only the status scan is required.
	possible := opts.Window <= len(rows)
	for i, row := range rows {
		// Poll before each block of at most rowPoll original coordinates.
		if i%rowPoll == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Reset occurs before processing the current row; gaps also terminate adjacency.
		if row.Reset || !row.Valid {
			count = 0
			state.clear()
		}
		// Start with canonical zero fields, even if an ignored payload is nonfinite.
		point := Point{EndNS: row.EndNS, Status: Gap}
		if !row.Valid {
			// Preserve the scheduled gap without decoding its ignored return payload.
			points[i] = point
			continue
		}
		if possible {
			if count == opts.Window {
				// A full previous window proves i>=W and both old left indices valid.
				// W>=2 ensures the old pair's second operand belongs to that window.
				left := i - opts.Window
				state.update(&state.a, rows[left].LogReturn, rows[left].LogReturn, true)
				state.update(&state.c, rows[left].LogReturn, rows[left+1].LogReturn, true)
			}
			// The new square always belongs to this valid segment.
			state.update(&state.a, row.LogReturn, row.LogReturn, false)
			if count > 0 {
				// Count>0 after reset/gap processing proves an immediate valid predecessor.
				state.update(&state.c, rows[i-1].LogReturn, row.LogReturn, false)
			}
		}
		// Saturate the count rather than allowing it to grow with the full input history.
		if count < opts.Window {
			count++
		}
		point.Count = count
		point.Status = Warmup
		if count == opts.Window {
			point.Status = Ready
			// Only complete windows need representability checks; transient sums may be wide.
			if err := pub.publish(ctx, &state, &point, i); err != nil {
				return nil, err
			}
		}
		// The point is complete but remains private until the facade commits all rows.
		points[i] = point
	}
	return points, nil
}
