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
// It selects a real training observation rather than interpolating neighboring values.
// Implementation: decompose n = q*bins + r, then compute b*q + ceil(b*r/bins).
// Inputs: 1 <= b < bins <= 256 and n >= 1, admitted by the caller.
// Returns: a rank in [1,n]; subtract one only at the sorted-buffer access.
// Errors: none after admission; b*q <= n and b*r+bins-1 <= 65280.
// Determinism: integer arithmetic only, with an upward rounding of the remainder.
// Complexity: Time O(1), Space O(1).
// AI-Hints: do not form b*n or use a floating-point quantile rank.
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
// Behavior highlights:
//   - Reuse one pair buffer across columns; store codes in column-major layout for
//     later histogram scans of one feature.
//   - All finite values, including signed zero and subnormals, retain their ordering.
//
// Inputs: active ctx; admitted row-major d, p and checked allocation layout l.
// Returns: private cuts and codes, or encoded{} on any observed cancellation.
// Errors: ctx.Err(); shape and allocation limits were checked before this stage.
// Determinism: ascending columns and ranks, exact comparisons, equality to the left.
// Complexity: Time O(d*(n*log(n)+B)), Space O(nd+n+d*min(B,n)).
// Notes: one column sort is noninterruptible; no input or workspace escapes Fit.
// AI-Hints: do not substitute midpoint thresholds or sort the caller's slice in place.
func prepareBins(ctx context.Context, d Data, p Plan, l layout) (encoded, error) {
	// Stage 1: stop before allocating the already-admitted workspace.
	if err := ctx.Err(); err != nil {
		return encoded{}, err
	}
	// The admitted cell product bounds both feature and column-major code offsets.
	out := encoded{cuts: make([][]float64, d.Cols), codes: make([]uint8, l.cells)}
	pairs := make([]pair, d.Rows)
	// Refill the same pair buffer; this retains no input backing array.
	for col := 0; col < d.Cols; col++ {
		// Stage 2: detach this column while preserving the original source coordinates.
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
		// Check the context immediately before the noninterruptible sorting stage.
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
		// No quantile or code is accepted if cancellation occurred during sorting.
		if err := ctx.Err(); err != nil {
			return encoded{}, err
		}
		// Stage 3: at most min(B,n)-1 nonmaximum distinct values become thresholds.
		cuts := make([]float64, 0, l.bins-1)
		maximum := pairs[len(pairs)-1].value
		// Select one-based ceiling ranks, coalescing duplicates without interpolation.
		for b := 1; b < p.Bins; b++ {
			// The ceiling rank is one-based; sorted buffer indices are zero-based.
			v := pairs[quantileRank(b, d.Rows, p.Bins)-1].value
			if v != maximum && (len(cuts) == 0 || v != cuts[len(cuts)-1]) {
				cuts = append(cuts, v)
			}
		}
		out.cuts[col] = cuts
		// A monotone sorted scan encodes all rows in O(n+B), rather than n searches.
		codes := out.codes[col*d.Rows : (col+1)*d.Rows]
		// The cursor itself has the representation used by the encoded workspace.
		// len(cuts) <= min(Bins, Rows)-1 <= 255; the loop can increment
		// at most to len(cuts), never from 255 to 256. No narrowing is needed.
		var bin uint8
		for i, item := range pairs {
			if err := poll(ctx, i); err != nil {
				return encoded{}, err
			}
			// Strict exceedance advances the bin; equal values stay on the left.
			for int(bin) < len(cuts) && item.value > cuts[bin] {
				bin++
			}
			// Restore the original row coordinate in the column-major output.
			codes[item.row] = bin
		}
	}
	// Fit owns this temporary artifact; it will never be installed in the Model.
	return out, nil
}
