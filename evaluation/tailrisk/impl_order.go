// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk orders signed losses without altering the caller input.
// This file maintains stable merge ordering and bounded cancellation polling.
package tailrisk

import "context"

// order copies admitted losses and sorts them by stable bottom-up merge.
// The caller's buffer never becomes a destination, even if cancellation interrupts a partial pass.
//
// Implementation:
//   - Stage 1: allocate two private length-n buffers after external size admission.
//   - Stage 2: copy at most pollInterval values per chunk, checking context before each.
//   - Stage 3: merge adjacent ascending runs into the other buffer, swap after each pass, and guard width doubling.
//
// Behavior highlights:
//   - Every destination write, including exhausted-run tails, counts toward cancellation polling.
//   - An equal value comes from the left run; signed int64 comparisons preserve all bits.
//
// Inputs:
//   - ctx: admitted usable context.
//   - losses: nonempty read-only int64 slice; 16n useful bytes already admitted.
//
// Returns:
//   - The private ordered slice on success; nil on cancellation. No source alias.
//
// Errors:
//   - ctx.Err() observed at a copy or merge checkpoint.
//
// Determinism:
//   - Increasing run width, block starts and destination index; left-side ties win.
//
// Complexity:
//   - Time O(n log n) for n >= 2 (including copy); Space 16n useful bytes, excluding allocator overhead.
//
// Notes:
//   - Partial buffers remain local on failure; allocation latency is outside the cancellation bound.
//
// AI-Hints:
//   - Never sort the caller slice, cast losses to float64, or replace this with an uninterruptible bulk sort.
//   - Compute endpoints from remaining length, and do not double width after a full final pass.
func order(ctx context.Context, losses []int64) ([]int64, error) {
	n := len(losses)                               // Admission has already bounded the combined workspace.
	src, dst := make([]int64, n), make([]int64, n) // Both arrays are privately owned.
	// Stage 1: copy the source in bounded chunks; do not read more after cancellation.
	for start := 0; start < n; {
		if err := ctx.Err(); err != nil {
			return nil, err // Neither private buffer is published.
		}
		end := start + min(pollInterval, n-start) // Safe even for the final short chunk.
		copy(src[start:end], losses[start:end])
		start = end // Advance exactly by the copied count.
	}
	// Stage 2: runs of width one are sorted; each pass doubles the covered run length.
	for width := 1; width < n; {
		for lo := 0; lo < n; {
			// Bound both endpoints by the remaining length, never by 2*width.
			mid := lo + min(width, n-lo)
			hi := mid + min(width, n-mid)
			i, j := lo, mid // Independent read cursors for the left and right runs.
			for k := lo; k < hi; k++ {
				// Global destination indices count all writes, including a lone run or tail.
				if k%pollInterval == 0 {
					if err := ctx.Err(); err != nil {
						return nil, err // Discard incomplete destination and source workspaces.
					}
				}
				// A left tie is stable; short-circuiting protects exhausted runs.
				if j == hi || (i < mid && src[i] <= src[j]) {
					dst[k] = src[i] // Left is available and wins, or right is exhausted.
					i++             // Consume one left element, preserving its run order.
				} else {
					dst[k] = src[j] // Right is available and strictly smaller, or left is exhausted.
					j++             // Consume one right element.
				}
			}
			lo = hi // Both runs are now merged; start at the next untouched block.
		}
		src, dst = dst, src // Only a completed pass becomes the next read source.
		// The completed pass covers the entire array when width exceeds n/2.
		if width > n/2 {
			break // Avoid an unrepresentable doubling and a useless pass.
		}
		width *= 2 // width <= n/2 proves the product is representable and <= n.
	}
	return src, nil // Stage 3: return only the fully ordered private cohort.
}
