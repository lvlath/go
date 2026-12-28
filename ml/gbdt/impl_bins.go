// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt builds train-only quantile thresholds and byte-sized bin codes.
// This file owns detached sorting and exact threshold equality semantics.
package gbdt

import (
	"cmp"
	"context"
	"slices"
)

// pair detaches one training cell from its row-major input while preserving row identity.
// Its ordering is value first and original row index second.
type pair struct {
	value float64
	row   int
}

// encoded is a training-only workspace; cut slices and column-major codes never escape Fit.
// A code is the count of thresholds strictly below its feature value.
type encoded struct {
	cuts  [][]float64
	codes []uint8
}

// quantileRank returns a one-based ceiling rank without forming b*n.
// b < bins <= 256 ensures both partial products and their sum are representable:
// b*(n/bins) <= n, and b*(n%bins)+(bins-1) <= 65280.
// Both summands are nonnegative and their sum is at most n. Time/space O(1).
func quantileRank(b, n, bins int) int {
	return b*(n/bins) + (b*(n%bins)+bins-1)/bins
}

// prepareBins sorts a detached pair buffer per feature and emits column-major codes.
// The sorted scan handles duplicate values once and needs no binary search per cell.
// Implementation:
//   - Stage 1: allocate one detached pair buffer, column cuts, and admitted codes.
//   - Stage 2: for each column, canonicalize zeros and sort by value then row.
//   - Stage 3: select observed ranks, deduplicate, and encode sorted observations.
//
// Determinism: ascending columns and ranks, exact comparisons, equality to the left.
// Complexity: Time O(d*(n*log(n)+B)), Space O(nd+n+d*min(B,n)).
// AI-Hints: do not substitute midpoint thresholds or sort the caller's slice in place.
func prepareBins(ctx context.Context, d Data, p Plan, l layout) (encoded, error) {
	if err := ctx.Err(); err != nil {
		return encoded{}, err
	}
	// The admitted cell product bounds both feature and column-major code offsets.
	out := encoded{cuts: make([][]float64, d.Cols), codes: make([]uint8, l.cells)}
	pairs := make([]pair, d.Rows)
	// Refill the same pair buffer; this retains no input backing array.
	for col := 0; col < d.Cols; col++ {
		for row := range pairs {
			if err := poll(ctx, row); err != nil {
				return encoded{}, err
			}
			// Convert only the sign of zero; do not scale or clip finite observations.
			v := d.X[row*d.Cols+col]
			if v == 0 {
				v = 0
			}
			pairs[row] = pair{value: v, row: row}
		}
		if err := ctx.Err(); err != nil {
			return encoded{}, err
		}
		// One column sort is the documented noninterruptible operation.
		slices.SortFunc(pairs, func(a, b pair) int {
			if c := cmp.Compare(a.value, b.value); c != 0 {
				return c
			}
			return cmp.Compare(a.row, b.row)
		})
		if err := ctx.Err(); err != nil {
			return encoded{}, err
		}
		// At most min(B,n)-1 nonmaximum distinct values can become thresholds.
		cuts := make([]float64, 0, l.bins-1)
		maximum := pairs[len(pairs)-1].value
		// Select one-based ceiling ranks, coalescing duplicates without interpolation.
		for b := 1; b < p.Bins; b++ {
			v := pairs[quantileRank(b, d.Rows, p.Bins)-1].value
			if v != maximum && (len(cuts) == 0 || v != cuts[len(cuts)-1]) {
				cuts = append(cuts, v)
			}
		}
		out.cuts[col] = cuts
		// A monotone sorted scan encodes all rows in O(n+B), rather than n searches.
		codes := out.codes[col*d.Rows : (col+1)*d.Rows]
		bin := 0
		for i, item := range pairs {
			if err := poll(ctx, i); err != nil {
				return encoded{}, err
			}
			// Strict exceedance advances the bin; equal values stay on the left.
			for bin < len(cuts) && item.value > cuts[bin] {
				bin++
			}
			codes[item.row] = uint8(bin) // At most 255 after validated quantile deduplication.
		}
	}
	return out, nil
}
