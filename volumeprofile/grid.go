// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile represents fixed signed-tick grids through ordered unsigned coordinates.
// This file owns exact projection and reconstruction of bin boundaries without signed-span arithmetic.
package volumeprofile

import (
	"fmt"
	"math"
)

// signOffset biases signed int64 coordinates into the ordered uint64 domain.
// The most significant bit separates negative and nonnegative signed ticks.
const signOffset uint64 = 1 << 63

// grid stores admitted price geometry and coverage policy in immutable value fields.
// Both endpoints are exact biased int64 coordinates; width is positive and bins is bounded.
// Only validateGrid constructs this state; zero grid is not a usable policy.
type grid struct {
	lower uint64 // Inclusive biased key of Options.MinTick.
	upper uint64 // Exclusive biased key of the mathematical upper endpoint.
	width uint64 // Positive exact width in ticks, admitted before conversion.
	bins  int    // Number of bins, bounded by MaxBins.
	bps   uint64 // Positive admitted coverage numerator, at most FullVolumeBPS.
}

// tickKey returns the exact mathematical tick + 2^63 without signed overflow.
// It maps the complete signed domain monotonically to the complete unsigned domain.
//
// Implementation:
//   - Stage 1: separate nonnegative ticks from negative ticks.
//   - Stage 2: add the unsigned bias for nonnegative ticks or subtract MinInt64 for negative ticks.
//   - Stage 3: convert only a nonnegative representable magnitude to uint64.
//
// Behavior highlights:
//   - MinInt64 maps to zero; zero maps to 2^63; MaxInt64 maps to MaxUint64.
//   - No signed subtraction is evaluated across opposite-sign price coordinates.
//
// Inputs: tick is any int64 price coordinate; Returns: its exact uint64 key.
// Errors: none; the mapping is total on the signed domain.
// Determinism: bijective, order-preserving and independent of the grid origin.
// Complexity: Time O(1), Space O(1); no allocations.
// AI-Hints: never replace the negative branch with an unchecked signed-to-unsigned cast.
func tickKey(tick int64) uint64 {
	if tick >= 0 { // The nonnegative signed tick is safe to convert before adding the bias.
		return signOffset + uint64(tick)
	}
	offset := tick - math.MinInt64 // Negative ticks have an exact nonnegative signed offset.
	if offset > 0 {                // Guard the unsigned conversion; MinInt64 is handled by the zero return.
		return uint64(offset)
	}
	return 0 // MinInt64 maps to the first unsigned coordinate.
}

// contains reports whether a signed price is inside the admitted half-open grid.
// Biased-key comparison preserves the mathematical signed ordering, even across zero.
// Implementation: map tick to its key; compare the inclusive lower and exclusive upper endpoints.
// Inputs: admitted grid and any int64 price tick; Returns: true exactly for an admitted price.
// Errors: none; the caller classifies false as ErrRange.
// Complexity: Time O(1), Space O(1).
// AI-Hints: upper is exclusive, regardless of lot volume or the number of bins.
func (g grid) contains(tick int64) bool {
	key := tickKey(tick)                   // Compare monotone keys rather than an overflowing signed distance.
	return key >= g.lower && key < g.upper // Shared boundaries belong to the bin on their right.
}

// index maps a prevalidated signed price to its zero-based bin.
// The distance is exact in unsigned key space even when it is wider than MaxInt64.
// Implementation: subtract the admitted lower key, then divide by the positive bin width.
// Inputs: admitted grid and a tick previously accepted by contains.
// Returns: unsigned index strictly less than g.bins; used directly for slice indexing.
// Errors: none under the admission precondition; this is not a public validator.
// Determinism: an exact shared boundary maps to the higher bin.
// Complexity: Time O(1), Space O(1).
// AI-Hints: keep range admission before subtraction; a signed price-minus-origin can overflow.
func (g grid) index(tick int64) uint64 {
	return (tickKey(tick) - g.lower) / g.width // Containment proves a nonnegative bounded quotient.
}

// tickFromKey reverses the monotone unsigned coordinate mapping.
// It normalizes the unsigned key into a representable nonnegative magnitude before converting.
//
// Implementation:
//   - Stage 1: associate the lower half of key space with the signed base MinInt64.
//   - Stage 2: if the key is in the upper half, remove one bias and select the signed base zero.
//   - Stage 3: convert only after the magnitude is explicitly within MaxInt64 and add the base.
//
// Behavior highlights: the normalization executes at most once, for keys at or above 2^63.
// Inputs: key is any uint64 coordinate; Returns: its unique signed tick.
// Errors: none; both the checked magnitude and the final signed sum are representable.
// Determinism: exact inverse of tickKey over the complete coordinate domain.
// Complexity: Time O(1), Space O(1); at most two range comparisons, no allocation.
// AI-Hints: do not rely on a wrapping signed cast or an unchecked conversion of a masked value.
func tickFromKey(key uint64) int64 {
	base := int64(math.MinInt64) // The lower half represents negative signed ticks.
	for {
		// Convert only after the exact operand is explicitly bounded by MaxInt64.
		if key <= math.MaxInt64 {
			return base + int64(key) // Either [MinInt64,-1] or [0,MaxInt64].
		}
		// The upper half needs exactly one subtraction; the next comparison succeeds.
		key -= signOffset
		base = 0 // The remaining magnitude is the nonnegative signed tick.
	}
}

// BinBounds returns the exact half-open signed-tick interval of a selected bin.
// It decodes POC, VAL and VAH without an overflowing signed index-times-width expression.
//
// Implementation:
//   - Stage 1: validate the complete Options value with the canonical grid validator.
//   - Stage 2: admit a zero-based bin index and compute endpoints in unsigned key space.
//   - Stage 3: convert both endpoints to their unique signed tick coordinates.
//
// Behavior highlights:
//   - Both endpoints are representable int64 values, even when the grid span exceeds MaxInt64.
//   - The lower bound is inclusive and the upper bound is exclusive, including for the last bin.
//
// Inputs:
//   - opts: complete value-copy grid policy; TicksPerBin, Bins and ValueAreaBPS must be admissible.
//   - index: zero-based bin index in [0, opts.Bins).
//
// Returns:
//   - lower, upper: exact signed tick endpoints with lower < upper.
//   - error: nil on success; on any error both returned ticks are zero and must not be used.
//
// Errors:
//   - ErrInvalidOption: invalid scalar policy, before any index check.
//   - ErrOverflow: unrepresentable grid endpoint, before any index check.
//   - ErrRange: index outside the validated grid, including undefined result indices (-1).
//
// Determinism:
//   - Pure O(1) coordinate calculation from the supplied Options and index.
//
// Complexity:
//   - Time O(1), Space O(1); no histogram allocation or trade traversal.
//
// Notes:
//   - This method does not require a Result or certify that the selected bin has volume.
//   - Retain the same Options used by Compute (or its preset) to interpret the returned indices.
//   - For the VA, combine the lower endpoint of VAL with the exclusive upper endpoint of VAH.
//
// AI-Hints:
//   - Check Result.Valid before decoding its indices; zero-volume indices are deliberately invalid.
//   - Do not interpret the POC interval as a uniquely identified trade price or VWAP.
func (opts Options) BinBounds(index int) (lower, upper int64, err error) {
	// Reuse canonical option and endpoint validation; avoid a second grid policy.
	g, err := validateGrid(opts)
	if err != nil {
		return 0, 0, err // Preserve option/overflow precedence and sentinel identity.
	}
	// Reject negative and one-past-end indices before the unsigned conversion.
	if index < 0 || index >= g.bins {
		return 0, 0, fmt.Errorf("bin index=%d: %w", index, ErrRange)
	}
	// The validated complete span fits the remaining uint64 key space, so each
	// subspan and both endpoint sums are bounded by g.upper without carry.
	start := g.lower + uint64(index)*g.width
	end := start + g.width
	// Translate each endpoint separately; the signed span need not fit int64.
	return tickFromKey(start), tickFromKey(end), nil
}
