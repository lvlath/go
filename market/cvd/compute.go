// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File compute.go implements the exact, ordered CVD recurrence.
// This file owns all signed conversion, checked prefix arithmetic and publication.

package cvd

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
)

const (
	// cancellationInterval bounds the number of records between context polls.
	// Entry and publication are checked independently of this interval.
	cancellationInterval = 1024

	// sellBoundary is the magnitude of MinInt64, one greater than MaxInt64.
	// Only a Sell record can use this magnitude as a signed delta.
	sellBoundary = uint64(math.MaxInt64) + 1

	// magnitudeWordBytes and magnitudeWordBits describe the two uint32 limbs
	// used for lossless, widening-only reconstruction of admitted magnitudes.
	magnitudeWordBytes = 4
	magnitudeWordBits  = 32
)

// signedMagnitude converts a nonnegative quantity to an exact positive-domain int64.
// Both ordinary Buy and Sell deltas share this single conversion boundary.
// Implementation:
//   - Stage 1: compare the unchanged uint64 operand with MaxInt64.
//   - Stage 2: reject an out-of-domain value before reconstructing either limb.
//   - Stage 3: encode the full quantity into fixed local bytes, decode two uint32
//     limbs and widen them to int64 before exact positional reconstruction.
//
// Behavior highlights:
//   - Zero and MaxInt64 are admitted exactly; 2^63 is not a nonnegative int64.
//   - Only widening uint32-to-int64 conversions are needed; no signed narrowing.
//
// Inputs:
//   - volume: quantity in the full uint64 storage domain.
//
// Returns:
//   - int64: exact nonnegative magnitude, or zero on error.
//
// Errors:
//   - ErrOverflow: volume exceeds MaxInt64.
//
// Determinism:
//   - Fixed little-endian limb order, independent of host byte order; no hidden state.
//
// Complexity:
//   - Time O(1), Space O(1); fixed eight-byte local storage, no heap allocation.
//
// Notes:
//   - The guard bounds the high limb to 31 bits; the low limb may use all 32 bits.
//   - The byte representation is internal and does not change quantity units.
//
// AI-Hints:
//   - Do not remove the range guard: the shifted high limb must remain nonnegative.
//   - Do not replace lossless limb decoding with unchecked narrowing or masking.
func signedMagnitude(volume uint64) (int64, error) {
	if volume > math.MaxInt64 { // Reject before the high limb could set the sign bit.
		return 0, ErrOverflow
	}
	var encoded [2 * magnitudeWordBytes]byte                                // Fixed local storage for the full uint64.
	binary.LittleEndian.PutUint64(encoded[:], volume)                       // Preserve all 64 source bits.
	low := int64(binary.LittleEndian.Uint32(encoded[:magnitudeWordBytes]))  // Exact widening.
	high := int64(binary.LittleEndian.Uint32(encoded[magnitudeWordBytes:])) // Exact widening.
	return (high << magnitudeWordBits) | low, nil                           // Disjoint limbs; high is at most 2^31-1.
}

// addDelta checks both bounds before addition; the bound expressions are safe
// even when delta equals MinInt64, since subtraction is not unary negation.
// Implementation:
//   - Stage 1: test the upper bound for a positive delta.
//   - Stage 2: test the lower bound for a negative delta.
//   - Stage 3: add only when the exact next prefix is representable.
//
// Inputs:
//   - prefix: the previously admitted signed sum after any current reset.
//   - delta: the independently admitted current signed contribution.
//
// Returns:
//   - int64: the exact next prefix, or zero on failure.
//
// Errors:
//   - ErrOverflow: mathematical prefix is outside [MinInt64, MaxInt64].
//
// Determinism:
//   - The checks depend only on the two operands.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Do not defer this check until segment end; every output prefix is mandatory.
//   - MinInt64-delta is representable for negative delta, including MinInt64 itself.
func addDelta(prefix, delta int64) (int64, error) {
	if delta > 0 && prefix > math.MaxInt64-delta { // Remaining positive headroom.
		return 0, ErrOverflow
	}
	if delta < 0 && prefix < math.MinInt64-delta { // Remaining negative headroom.
		return 0, ErrOverflow
	}
	return prefix + delta, nil // Zero and all admitted opposite-sign sums are safe.
}

// accumulate writes private output buffers in one forward pass.
// Reset precedes the current record. Every prefix is checked before storage.
// Implementation:
//   - Stage 1: allocate the five aligned channels once, including empty slices.
//   - Stage 2: poll cancellation, reset, admit delta and unknown quantity, then check the prefix.
//   - Stage 3: write all channels at the current index and check context before publication.
//
// Behavior highlights:
//   - Completeness is derived from the nonnegative, checked unknown prefix; no separate
//     mutable completeness state can drift out of synchronization.
//
// Inputs:
//   - ctx: validated non-nil context; cancellation remains possible during computation.
//   - trades, reset: validated equal-length read-only slices with an initial anchor.
//   - opts: validated provenance and policy, passed by value.
//
// Returns:
//   - *Result: detached output, or nil on any failure, including late cancellation.
//
// Errors:
//   - ErrSide, ErrOverflow: wrapped with the failing record index and channel.
//   - ctx.Err(): returned unchanged at a cancellation checkpoint.
//
// Determinism:
//   - Ascending input indices; no reordering, coalescing or look-ahead.
//
// Complexity:
//   - Time O(n), output Space O(n), auxiliary Space O(1); no successful per-record allocation.
//
// Notes:
//   - The caller must not mutate inputs concurrently. The kernel does not retain them.
//
// AI-Hints:
//   - Never clear unknown quantity on a known trade or set Valid=false for a tracked Unknown.
//   - Never negate MinInt64 or apply a symmetric volume bound to both known sides.
//   - Do not publish a prefix result after a failed record or canceled batch.
func accumulate(ctx context.Context, trades []Trade, reset []bool, opts Options) (*Result, error) {
	// Stage 1: allocate each output channel independently after shape/size admission.
	n := len(trades)
	r := &Result{
		Delta:         make([]int64, n),  // One exact signed contribution per record.
		Cumulative:    make([]int64, n),  // One checked signed prefix per record.
		UnknownVolume: make([]uint64, n), // Independent unsigned uncertainty channel.
		Valid:         make([]bool, n),   // Set true only for admitted output positions.
		Complete:      make([]bool, n),   // Derive from the current unknown prefix.
		Method:        opts.Method,       // Preserve upstream provenance without inference.
	}
	var prefix int64   // Signed total since the most recent reset.
	var unknown uint64 // Nonnegative unknown quantity since the most recent reset.

	// Stage 2: process records in the only order that preserves every required prefix.
	for i, trade := range trades {
		if i%cancellationInterval == 0 { // Also poll before the first record after allocation.
			if err := ctx.Err(); err != nil {
				return nil, err // Private channels are discarded, not partially published.
			}
		}
		if reset[i] {
			prefix, unknown = 0, 0 // The current record belongs to the new segment.
		}
		// Admit the side and its signed contribution before touching either prefix.
		var delta int64 // Unknown contributes zero without signed conversion.
		var err error
		switch trade.Side {
		case Buy, Sell:
			if trade.Side == Sell && trade.Volume == sellBoundary {
				delta = math.MinInt64 // Only Sell admits this extra magnitude.
			} else {
				delta, err = signedMagnitude(trade.Volume) // Shared exact magnitude admission.
				if trade.Side == Sell {
					delta = -delta // The admitted magnitude is at most MaxInt64, or zero on error.
				}
			}
		case Unknown:
			if opts.UnknownPolicy == RejectUnknown {
				err = ErrSide // Strict policy rejects even zero-quantity Unknown.
			}
		default:
			err = ErrSide // Unsupported codes are not unknown classifications.
		}
		if err != nil {
			return nil, fmt.Errorf("trade[%d] delta: %w", i, err)
		}
		if trade.Side == Unknown { // Reaching this branch implies TrackUnknown.
			if trade.Volume > math.MaxUint64-unknown { // Check available unsigned headroom.
				return nil, fmt.Errorf("trade[%d] unknown volume: %w", i, ErrOverflow)
			}
			unknown += trade.Volume // Zero leaves completeness unchanged.
		}
		prefix, err = addDelta(prefix, delta) // Check this prefix, not only the segment total.
		if err != nil {
			return nil, fmt.Errorf("trade[%d] cumulative: %w", i, err)
		}
		// Write only admitted values; unknown volume never enters the signed sum.
		r.Delta[i], r.Cumulative[i], r.UnknownVolume[i] = delta, prefix, unknown
		r.Valid[i], r.Complete[i] = true, unknown == 0 // Numeric validity is not completeness.
	}

	// Stage 3: catch cancellation after the last periodic poll, including empty batches.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil // Transfer detached channels to the caller only after complete success.
}
