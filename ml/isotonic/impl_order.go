// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic orders borrowed observations without copying their payload.
// This file owns stable index sorting and signed-zero canonicalization.
package isotonic

import "context"

// canonicalScore maps either signed zero to positive zero for published endpoints.
// All finite nonzero coordinates, including subnormals, are preserved bit-for-bit.
// Time and space O(1); the caller-owned observation is never modified.
func canonicalScore(s float64) float64 {
	if s == 0 {
		return 0
	}
	return s
}

// orderRows performs bottom-up stable merge sort on two index buffers.
// Every destination position is written once per pass and polled for cancellation.
// Inputs: admitted nonempty rows and active context. Returns: detached index permutation or nil on error.
// Determinism: ascending score with the original index as the tie-breaker.
// Complexity: O(n log n) time, two n-element native-index arrays.
// AI-Hints: do not substitute an unstable or non-cancellable library sort.
func orderRows(ctx context.Context, rows []Observation) ([]int, error) {
	// Admission bounds n and every doubled run width well below MaxInt.
	n := len(rows)
	a, b := make([]int, n), make([]int, n)
	// Initialize the identity permutation; each singleton run is already sorted.
	for i := range a {
		if err := poll(ctx, i); err != nil {
			return nil, err
		}
		a[i] = i
	}
	// Merge adjacent sorted runs, truncating the final run at n.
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
		// Reuse the previous source as the next destination; no per-pass allocation.
		a, b = b, a
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return a, nil
}
