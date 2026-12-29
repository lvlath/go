// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import "context"

// canonicalScore normalizes only a local scalar, retaining all nonzero values.
func canonicalScore(s float64) float64 {
	if s == 0 {
		return 0
	}
	return s
}

// orderRows performs bottom-up stable merge sort on two index buffers.
// Every destination position is written once per pass and polled for cancellation.
func orderRows(ctx context.Context, rows []Observation) ([]int, error) {
	n := len(rows)
	a, b := make([]int, n), make([]int, n)
	for i := range a {
		if err := poll(ctx, i); err != nil {
			return nil, err
		}
		a[i] = i
	}
	for width := 1; width < n; width *= 2 {
		for lo := 0; lo < n; lo += 2 * width {
			mid, hi := min(lo+width, n), min(lo+2*width, n)
			i, j := lo, mid
			for k := lo; k < hi; k++ {
				if err := poll(ctx, k); err != nil {
					return nil, err
				}
				// Left wins ties, preserving original index order across merge runs.
				if j >= hi || (i < mid && rows[a[i]].Score <= rows[a[j]].Score) {
					b[k] = a[i]
					i++
				} else {
					b[k] = a[j]
					j++
				}
			}
		}
		a, b = b, a
	}
	return a, ctx.Err()
}
