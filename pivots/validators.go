// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines centralized admission for numerical inputs and continuation state.
// This file implements checked index and payload arithmetic before any working allocation.
package pivots

import (
	"context"
	"math"
)

// stateVersion fixes the public continuation format; it is independent of ring layout.
const stateVersion uint16 = 1

// pollInterval is the maximum logical block size between context checks in batch phases.
const pollInterval = 256

// Conservative portable element payload bounds in bytes. These are admission
// limits, not an operating-system memory budget; no unsafe size inspection is needed.
const (
	valueBytes = 8  // One float64 in the chronological tail.
	pointBytes = 16 // One int64 index and one float64 value in a monotone queue.
	eventBytes = 32 // Kind, two int64 indices, float64 value and possible alignment.
)

// windowWidth validates the explicit shoulder policy before evaluating its sum.
// Go int is at most 64 bits, so admission against MaxInt also proves int64 representability.
//
// Implementation:
//   - Stage 1: reject nonpositive shoulders before any subtraction.
//   - Stage 2: check the remaining integer headroom, then compute W.
//
// Inputs: opts is a value-copy configuration, with shoulders measured in observations.
// Returns: full width W, or zero and ErrOption for an invalid or overflowing sum.
// Determinism: exact integer comparisons, no implicit defaults.
// Complexity: Time O(1), Space O(1).
// AI-Hints: checking a sum after overflowing it is too late, even for empty histories.
func windowWidth(opts Options) (int, error) {
	// Positive Right makes MaxInt-1-Right safe, and short-circuiting excludes negative operands.
	if opts.Left < 1 || opts.Right < 1 || opts.Left > math.MaxInt-1-opts.Right {
		return 0, ErrOption
	}
	return opts.Left + opts.Right + 1, nil // The admitted sum is representable.
}

// validateBatch admits structural inputs in the canonical public error order.
// No values are read and no buffers are allocated at this boundary.
//
// Implementation:
//   - Stage 1: reject nil or canceled context.
//   - Stage 2: validate width; check the exact mask length, if supplied.
//   - Stage 3: return the derived width for both validation and computation phases.
//
// Inputs: ctx, x, valid, opts follow DetectResult; x and valid are read-only.
// Returns: admitted width, or zero and the first structural/context error.
// Errors: ErrNilContext, ctx.Err(), ErrOption, ErrShape, in that order.
// Determinism: structural checks precede all numerical observations.
// Complexity: Time O(1) excluding Context implementation cost, Space O(1).
// AI-Hints: a non-nil empty mask is not equivalent to nil when len(x)>0.
func validateBatch(ctx context.Context, x []float64, valid []bool, opts Options) (int, error) {
	if ctx == nil {
		return 0, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	width, err := windowWidth(opts)
	if err != nil {
		return 0, err
	}
	if valid != nil && len(valid) != len(x) {
		return 0, ErrShape // Do not silently truncate or pad the original grid.
	}
	return width, nil
}

// finite tests membership in the exact float64 comparison domain.
// Negative numbers, both zeros and subnormals are valid; NaN and infinities are not.
//
// Inputs: x is a scalar payload, tested only when marked valid.
// Returns: true exactly for a finite float64 value.
// Complexity: Time O(1), Space O(1); no arithmetic on the observed value.
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// canonicalZero normalizes either signed zero without changing any nonzero bits.
// It is applied to admitted observations before they enter retained state.
//
// Inputs: x is a previously validated finite scalar.
// Returns: positive zero when x==0, otherwise the original value.
// Complexity: Time O(1), Space O(1).
// AI-Hints: do not clamp subnormals or introduce an approximate equality threshold.
func canonicalZero(x float64) float64 {
	if x == 0 {
		return 0 // A literal zero has the canonical positive sign bit.
	}
	return x
}

// validateHistory admits every valid scalar before any working allocation.
// Even an all-warm-up batch must reject a valid non-finite value.
//
// Implementation:
//   - Stage 1: scan original indices ascending, polling at each block start.
//   - Stage 2: inspect only valid values; skip every masked payload without interpretation.
//   - Stage 3: check the context after the final (possibly empty) block.
//
// Inputs: structurally admitted ctx, x and mask; no ownership transfer.
// Returns: nil after complete validation; ErrNonFinite or ctx.Err() otherwise.
// Determinism: the first encountered failure in ascending scan order is returned.
// Complexity: Time O(n), Space O(1), with at most pollInterval values between polls.
// AI-Hints: do not move this pass behind the short-window return or event filtering.
func validateHistory(ctx context.Context, x []float64, valid []bool) error {
	for i, v := range x {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err // Cancellation at this boundary precedes the current value.
			}
		}
		if (valid == nil || valid[i]) && !finite(v) {
			return ErrNonFinite // False mask entries never enter the numeric domain.
		}
	}
	return ctx.Err() // Includes the empty input and final partial block.
}

// validateState checks the caller's complete continuation artifact before replay.
// A shorter tail is admissible after a gap; state validation does not authenticate history.
//
// Implementation:
//   - Stage 1: match format version, exact configuration and nonnegative Next.
//   - Stage 2: check both chronological suffix bounds before reading its values.
//   - Stage 3: reject any non-finite stored observation.
//
// Inputs: state is read-only; opts and width belong to the configured receiver.
// Returns: nil for a compatible state, ErrState for any structural or numeric violation.
// Determinism: metadata, length, then value order; no mutation on rejection.
// Complexity: Time O(len(Tail)), Space O(1).
// AI-Hints: never require len(Tail)==W-1; valid history may have just restarted.
func validateState(state State, opts Options, width int) error {
	if state.Version != stateVersion || state.Options != opts || state.Next < 0 {
		return ErrState
	}
	// len is an int, which always fits int64; the subtraction in Restore is then safe.
	if len(state.Tail) >= width || int64(len(state.Tail)) > state.Next {
		return ErrState
	}
	for _, v := range state.Tail {
		if !finite(v) {
			return ErrState // A serialized tail consists entirely of valid observations.
		}
	}
	return nil
}

// plannedCapacity admits a geometric growth step without allocation or mutation.
// It respects both the logical ring/output bound and the portable byte payload bound.
//
// Implementation:
//   - Stage 1: intersect the logical limit with MaxInt/bytesPerElement.
//   - Stage 2: reject an unrepresentable request or reuse sufficient existing capacity.
//   - Stage 3: double safely, saturating at the checked limit instead of overflowing.
//
// Inputs: nonnegative current/needed/limit and positive bytesPerElement from trusted storage callers.
// Returns: an admitted capacity, or zero and ErrRange.
// Determinism: growth depends only on current capacity, demand and explicit bounds.
// Complexity: Time O(1), Space O(1); copying belongs to the allocation caller.
// Notes: byte representability is not a promise of available physical memory.
// AI-Hints: do not reserve the logical period when actual demand is small.
func plannedCapacity(current, needed, limit, bytesPerElement int) (int, error) {
	limit = min(limit, math.MaxInt/bytesPerElement) // Avoid multiplying untrusted counts.
	if needed > limit {
		return 0, ErrRange
	}
	if needed <= current {
		return current, nil // Reuse storage without a new allocation.
	}
	// current<=limit; avoid overflow before multiplying.
	if current > limit/2 {
		return limit, nil
	}
	return max(needed, current*2), nil // Growth is geometric except at the admitted ceiling.
}
