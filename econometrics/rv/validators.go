// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv admits explicit regular return grids.
// This file fixes error precedence and safe timestamp arithmetic before allocation.
package rv

import (
	"context"
	"math"
)

// validate completes the entire admission pass without allocating output storage.
// No arithmetic window or publication error can precede a later invalid input row.
// Implementation:
//   - Stage 1: check context, options, shape and representable output bytes in order.
//   - Stage 2: scan each endpoint, then its observed payload, in ascending index order.
//   - Stage 3: return success only after every scheduled interval is admitted.
//
// Behavior highlights: gap/reset never relax grid validation; invalid payloads are ignored.
// Inputs: ctx, borrowed rows and explicit options from Compute.
// Returns: nil if admitted; otherwise the first canonical sentinel or context error.
// Errors:
//   - ErrNilContext and ctx.Err before all option or data checks.
//   - ErrOptions, ErrNilInput, ErrEmptyInput, ErrLimit before the row scan.
//   - ErrGrid then ErrNonFinite at each original row; ctx.Err at block checkpoints.
//
// Determinism: structural gates precede per-row time and observed-return checks.
// Complexity: O(n) time, O(1) auxiliary space, context poll every 128 rows.
// AI-Hints: do not replace safe subtraction with previous+cadence or epoch divisibility.
func validate(ctx context.Context, rows []Observation, opts Options) error {
	// Reject a nil interface before invoking its methods; cancellation takes
	// precedence over invalid options, even for a missing grid.
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// The count is bounded below, not above by MaxRows; short histories are legal.
	if opts.Window < minimumWindow || opts.CadenceNS <= 0 {
		return ErrOptions
	}
	// Omitted and explicitly empty input are distinguishable caller errors.
	if rows == nil {
		return ErrNilInput
	}
	if len(rows) == 0 {
		return ErrEmptyInput
	}
	// Divide before multiplying to ensure the entire point payload fits an int.
	// The 56-byte bound is conservative on narrower supported architectures.
	if len(rows) > MaxRows || len(rows) > math.MaxInt/pointBytesBound {
		return ErrLimit
	}
	for i, row := range rows {
		// Poll before inspecting the first row of each bounded validation block.
		if i%rowPoll == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// The first endpoint establishes a nonnegative origin. Subsequent ordered
		// endpoints are therefore nonnegative, making their positive difference safe.
		if i == 0 {
			if row.EndNS < opts.CadenceNS {
				return rowError(i, fieldEnd, ErrGrid)
			}
		} else {
			previous := rows[i-1].EndNS
			// Short-circuit before subtraction even for a malicious negative endpoint.
			if row.EndNS <= previous || row.EndNS-previous != opts.CadenceNS {
				return rowError(i, fieldEnd, ErrGrid)
			}
		}
		// The grid error on this row takes precedence; a missing return has no numeric domain.
		if row.Valid && (math.IsNaN(row.LogReturn) || math.IsInf(row.LogReturn, 0)) {
			return rowError(i, fieldReturn, ErrNonFinite)
		}
	}
	return nil
}
