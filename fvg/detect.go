// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg scans validated price ranges in causal confirmation order.
// This file owns the single three-bar detection kernel and result publication.
package fvg

import "context"

// scan traverses validated bars in confirmation order without future lookups.
// The two directions are mutually exclusive for valid candle geometry.
//
// Implementation:
//   - Stage 1: create a non-nil, initially empty owning event slice.
//   - Stage 2: walk confirmation indices and apply the exact width predicate to disjoint ranges.
//   - Stage 3: check cancellation and return the complete slice only on success.
//
// Behavior highlights:
//   - At most one event is emitted per confirmation index; overlapping zones remain distinct.
//   - Short histories and histories with no eligible gaps share the same empty-success behavior.
//
// Inputs:
//   - ctx: validated non-nil context.
//   - high, low: validated equal-length finite slices satisfying low <= high.
//   - minimum: finite nonnegative price-unit threshold.
//
// Returns:
//   - []Gap: detached scalar events, or nil on cancellation.
//   - error: ctx.Err() when interruption is observed, otherwise nil.
//
// Errors:
//   - Cancellation or deadline errors during the scan or at publication.
//
// Determinism:
//   - Ascending confirmation index, strict geometry, inclusive exact width comparison.
//
// Complexity:
//   - Time O(n), Space O(g) for g events including amortized append growth.
//   - O(1) auxiliary state; no sorting, history copy or look-ahead state.
//
// Notes:
//   - The caller must finish validation before invoking this private kernel.
//
// AI-Hints:
//   - Do not require a middle-bar direction or inspect future touches or fills here.
//   - Do not preallocate len(high) events for a sparse or empty output.
func scan(ctx context.Context, high, low []float64, minimum float64) ([]Gap, error) {
	// Allocate only as events occur; the empty result remains non-nil without heap storage.
	gaps := make([]Gap, 0)

	// The first possible confirmation is the third bar; earlier prefixes have no candidate.
	for i := 2; i < len(high); i++ {
		// Poll at the first candidate and every fixed interval thereafter.
		if (i-2)%cancellationStride == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err // Never expose a partially collected event list.
			}
		}

		first := i - 2 // Anchor the pattern to two bars before confirmation.

		// A bullish candidate requires strict separation; touching is not a gap.
		if low[i] > high[first] {
			// A rejected bullish width cannot also be bearish under valid candle geometry.
			if widthAtLeast(high[first], low[i], minimum) {
				gaps = append(gaps, Gap{
					First:       first,
					Middle:      i - 1,
					ConfirmedAt: i,
					Lower:       high[first],
					Upper:       low[i],
					Direction:   Bullish,
				})
			}
			// Bearish geometry is the mirror image, with the original endpoints in ascending order.
		} else if high[i] < low[first] && widthAtLeast(high[i], low[first], minimum) {
			gaps = append(gaps, Gap{
				First:       first,
				Middle:      i - 1,
				ConfirmedAt: i,
				Lower:       high[i],
				Upper:       low[first],
				Direction:   Bearish,
			})
		}
	}

	// Even empty and short scans must observe cancellation before successful publication.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return gaps, nil
}
