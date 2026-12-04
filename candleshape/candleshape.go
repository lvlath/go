// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape computes stateless normalized morphology on the original index grid.
// This file owns the scalar kernel and the single transactional batch traversal.
package candleshape

import (
	"context"
	"fmt"
)

// cancellationStride bounds the number of completed logical rows between context polls.
// Masked rows count toward the same bound; the final publication poll is independent.
const cancellationStride = 256

// describeValidated computes a Shape from a finite, geometrically valid observation.
// It separates missing/flat state and directional comparison from rounded proportions.
//
// Implementation:
//   - Stage 1: mark the admitted observation present and handle a zero range.
//   - Stage 2: compare original endpoints; order only the two body endpoints.
//   - Stage 3: compute three independent ratios and publish the complete value.
//
// Inputs:
//   - b: already admitted Bar, passed by value.
//
// Returns:
//   - Shape: Valid=true; Defined iff High>Low; direction derived before division.
//
// Determinism:
//   - Equal opening and closing prices produce zero direction, even with signed zeros.
//
// Complexity:
//   - Time O(1), Space O(1) for binary64, including the exact fallback.
//
// AI-Hints:
//   - A rounded zero Body must never erase an actual change in price.
func describeValidated(b Bar) Shape {
	s := Shape{Valid: true} // Unmasked and validated, regardless of range.
	if b.High == b.Low {
		return s // A flat candle has no denominator; its numerical fields stay positive zero.
	}
	s.Defined = true        // A positive exact range exists even when a float64 subtraction overflows.
	a, z := b.Open, b.Close // Preserve temporal roles until the direction has been classified.
	switch {
	case z > a:
		s.Direction = DirectionUp // The body endpoints are already ascending.
	case z < a:
		s.Direction = DirectionDown // Preserve the original direction before ordering the body.
		a, z = z, a                 // The nonnegative body numerator is now z-a.
	}
	s.Body, s.Upper, s.Lower = proportions(b.High, b.Low, a, z)
	return s // All three independent ratios and both flags are complete.
}

// proportions computes correctly rounded ratios for Low <= a <= z <= High and High > Low.
// The fast and wide paths implement the same exact rational law, not separate modes.
//
// Implementation:
//   - Stage 1: certify the exactness of the denominator and each numerator separately.
//   - Stage 2: use hardware division only when every difference is exactly representable.
//   - Stage 3: otherwise decode exact integer differences and round each ratio once.
//
// Inputs:
//   - high, low: finite ordered bounds; a, z: ascending body endpoints within them.
//
// Returns:
//   - body, upper, lower: independently rounded nonnegative finite fractions in [0,1].
//
// Determinism:
//   - Nearest-even per fraction; exact zeros are canonical positive zeros.
//
// Complexity:
//   - Fast path O(1); exact path O(w*p) for w=33 limbs and p<=52 fractional steps.
//   - Both are O(1) for binary64; Space O(w) fixed stack workspace.
//
// AI-Hints:
//   - Finiteness alone does not certify exact differences. Never derive a residual fraction.
func proportions(high, low, a, z float64) (body, upper, lower float64) {
	r, rOK := exactDifference(high, low)    // Denominator, possibly beyond the finite float64 range.
	nBody, bOK := exactDifference(z, a)     // Nonnegative body length.
	nUpper, uOK := exactDifference(high, z) // Distance from the upper body endpoint to High.
	nLower, lOK := exactDifference(a, low)  // Distance from Low to the lower body endpoint.
	if rOK && bOK && uOK && lOK {
		// Certified operands make each hardware division the sole rounding of that ratio.
		return nBody / r, nUpper / r, nLower / r
	}
	d := difference(high, low) // One exact shared denominator in units of 2^-1074.
	// Independent numerators and remainder-based rounding preserve tiny shadows and bodies.
	return exactRatio(difference(z, a), &d),
		exactRatio(difference(high, z), &d),
		exactRatio(difference(a, low), &d)
}

// seriesValidated scans one admitted index grid and publishes only a complete artifact.
// Its reader abstracts row or column storage without introducing a second traversal.
//
// Implementation:
//   - Stage 1: allocate one detached, zero-initialized output.
//   - Stage 2: poll context, apply the mask, then read, validate and compute each present row.
//   - Stage 3: perform a final cancellation check before publishing the result.
//
// Inputs:
//   - ctx: admitted context; n: admitted input length; valid: nil or length n.
//   - readBar: trusted internal reader of one present row, valid for indices [0,n).
//
// Returns:
//   - []Shape: complete caller-owned slice, including non-nil empty; nil on error.
//
// Errors:
//   - ctx.Err() at checkpoints; ErrValue or ErrOHLC wrapped with the original index.
//
// Determinism:
//   - Ascending original index; first rejected present row; mask gates all reads.
//
// Complexity:
//   - Time O(n), Space O(n) result and O(1) auxiliary space; no per-row allocations.
//
// Notes:
//   - A Shape is no larger than the 32-byte Bar on supported Go targets. For columns,
//     validateColumns checks the portable output-size bound before allocation.
//     Runtime memory exhaustion is outside the recoverable error protocol.
//
// AI-Hints:
//   - Do not move readBar above the mask or cancellation check, or publish out on error.
func seriesValidated(ctx context.Context, n int, valid []bool, readBar func(int) Bar) ([]Shape, error) {
	out := make([]Shape, n) // Zero initialization encodes missing rows without extra writes.
	for i := range out {
		if i%cancellationStride == 0 && i != 0 { // Admission already polled before index zero.
			if err := ctx.Err(); err != nil {
				return nil, err // Discard the private prefix, including masked-only prefixes.
			}
		}
		if valid != nil && !valid[i] {
			continue // Do not call the reader: even malformed masked payloads are outside the domain.
		}
		b := readBar(i) // Materialize only this admitted observation by value.
		if err := validateBar(b); err != nil {
			return nil, fmt.Errorf("candleshape: bar[%d]: %w", i, err) // Preserve the sentinel and grid index.
		}
		out[i] = describeValidated(b) // The same scalar arithmetic as Describe.
	}
	if err := ctx.Err(); err != nil {
		return nil, err // Includes empty input and cancellation after the last row.
	}
	return out, nil // The only publication point; no package-side retention.
}
