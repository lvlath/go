// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk orders signed losses without altering the caller input.
// This file maintains stable merge ordering and bounded cancellation polling.
package tailrisk

import "context"

// order copies the input in bounded chunks and merges runs bottom-up.
// Every destination write, including an exhausted-run tail, counts toward polling.
func order(ctx context.Context, losses []int64) ([]int64, error) {
	n := len(losses)
	src, dst := make([]int64, n), make([]int64, n)
	for start := 0; start < n; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + min(pollInterval, n-start)
		copy(src[start:end], losses[start:end])
		start = end
	}
	for width := 1; width < n; {
		for lo := 0; lo < n; {
			// Bound each endpoint by the remaining length, never by 2*width.
			mid := lo + min(width, n-lo)
			hi := mid + min(width, n-mid)
			i, j := lo, mid
			for k := lo; k < hi; k++ {
				if k%pollInterval == 0 {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
				}
				// A left tie is stable; short-circuiting protects exhausted runs.
				if j == hi || (i < mid && src[i] <= src[j]) {
					dst[k] = src[i]
					i++
				} else {
					dst[k] = src[j]
					j++
				}
			}
			lo = hi
		}
		src, dst = dst, src
		// The completed pass already covers the entire array at this width.
		if width > n/2 {
			break
		}
		width *= 2
	}
	return src, nil
}
