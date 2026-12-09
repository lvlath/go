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

// BinBounds returns the exact half-open signed-tick interval of a selected bin.
// It decodes POC, VAL and VAH without an overflowing signed index-times-width expression.
//
// Implementation:
//   - Stage 1: validate the complete Options value with the canonical grid validator.
//   - Stage 2: admit a zero-based bin index and divide the signed origin by the positive width.
//   - Stage 3: reconstruct the lower endpoint from its shifted quotient and remainder,
//     then add one width to obtain the exclusive upper endpoint.
//
// Behavior highlights:
//   - Both endpoints are representable int64 values, even when the grid span exceeds MaxInt64.
//   - The shifted quotient product is representable for an admitted lower bin endpoint;
//     no unsigned-to-signed coordinate conversion or arbitrary-precision workspace is needed.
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
//   - The signed quotient reconstruction uses the room reserved for the queried bin width.
//
// AI-Hints:
//   - Check Result.Valid before decoding its indices; zero-volume indices are deliberately invalid.
//   - Do not interpret the POC interval as a uniquely identified trade price or VWAP.
//   - Do not reuse the lower-endpoint quotient product at index Bins: without the reserved
//     bin width, a negative remainder can hide an unrepresentable intermediate product.
func (opts Options) BinBounds(index int) (lower, upper int64, err error) {
	// Reuse canonical option and endpoint validation; avoid a second grid policy.
	g, err := validateGrid(opts)
	if err != nil {
		return 0, 0, err // Preserve option/overflow precedence and sentinel identity.
	}
	// Reject negative and one-past-end indices before reconstructing any endpoint.
	if index < 0 || index >= g.bins {
		return 0, 0, fmt.Errorf("bin index=%d: %w", index, ErrRange)
	}

	// Stage 2: decompose the original signed origin, a = q*w+r, using Go's
	// truncating division. The admitted width w is positive, so even MinInt64
	// is safe to divide; the remainder satisfies -w < r < w.
	width := opts.TicksPerBin         // Retain the original signed positive width.
	quotient := opts.MinTick / width  // Signed quotient; never negate MinInt64.
	remainder := opts.MinTick % width // Signed residual, with the sign of the origin or zero.

	// Stage 3: for an admitted index k, L=a+k*w and H=L+w are representable.
	// The mathematical product P=(q+k)*w equals L-r. If r<0, then
	// L <= P < H <= MaxInt64. If r>0, the origin and q are nonnegative,
	// so 0 <= P <= L; if r=0, P=L. Thus P and q+k both fit int64
	// (w>=1). Converting the admitted int index to int64 is lossless.
	start := (quotient+int64(index))*width + remainder // Exact lower tick, without forming k*w alone.
	end := start + width                               // H is within the previously admitted grid.
	return start, end, nil                             // Publish the exact half-open signed interval.
}
