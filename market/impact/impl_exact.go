// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact implements exact arithmetic on admitted positive price grids.
// This file owns widening, signed differences, weighting and independent rational publication.
package impact

import "math/big"

// midpoint2 writes the exact twice-midpoint of an admitted quote.
// The sum may use 64 bits even though each price fits positive int64.
//
// Implementation:
//   - widen both ticks into distinct reusable integers, then add.
//
// Inputs:
//   - dst and scratch are distinct caller-owned integers; q is an admitted quote.
//
// Returns:
//   - dst contains bid+ask; scratch is overwritten and must not hold live evidence.
//
// Complexity:
//   - O(1) bounded-width work and scratch; no per-row temporary owner required.
//
// AI-Hints:
//   - never form the sum in int64, and never alias dst and scratch.
func midpoint2(dst, scratch *big.Int, q Quote) {
	// Widen each operand before the potentially overflowing addition.
	dst.SetInt64(q.BidTick)
	scratch.SetInt64(q.AskTick)
	dst.Add(dst, scratch)
}

// signedDiff writes s*(a-b) for admitted double-tick values and an admitted side.
// Buy preserves the subtraction; Sell negates it without narrowing the magnitude.
//
// Inputs:
//   - a and b are read-only wide operands; dst is independent reusable storage.
//
// Complexity:
//   - O(1) bounded-width time and scratch; no rounding or allocation policy change.
func signedDiff(dst, a, b *big.Int, side Side) {
	// Compute the exact difference first; its signed magnitude may exceed int64.
	dst.Sub(a, b)
	// Apply the executing-side convention only after the subtraction.
	if side == Sell {
		dst.Neg(dst)
	}
}

// weightedAdd adds one signed double-tick contribution to a population numerator.
// The sum of admitted lot weights bounds the absolute accumulation below 2^128.
//
// Inputs:
//   - value and weight are read-only; scratch and sum are independent mutable integers.
//
// Complexity:
//   - O(1) bounded-width time and temporary state for the admitted grid.
func weightedAdd(sum, value, weight, scratch *big.Int) {
	// Multiply in wide arithmetic before adding; do not narrow or round row contributions.
	scratch.Mul(value, weight)
	sum.Add(sum, scratch)
}

// average converts an accumulated double-tick numerator to ticks per lot.
// Only an empty population has no mean; a zero numerator with positive lots is defined.
//
// Inputs:
//   - sum is read-only; lots is the exact population weight, not necessarily FilledLots.
//
// Returns:
//   - a fresh reduced rational or nil; its integer words do not alias sum or denominator.
//
// Complexity:
//   - O(1) bounded-width work and publication; the denominator may need 65 bits.
//
// AI-Hints:
//   - matched means must all use MatchedLots, never FilledLots or row count.
func average(sum *big.Int, lots uint64) *big.Rat {
	// Keep an absent population distinct from an exact numerical zero.
	if lots == 0 {
		return nil
	}
	// Widen the unsigned quantity before doubling; 2*MaxUint64 exceeds uint64.
	var den big.Int
	den.SetUint64(lots)
	den.Lsh(&den, 1)
	// SetFrac copies the operands and normalizes the independently owned result.
	return new(big.Rat).SetFrac(sum, &den)
}

// cloneRat copies an optional rational without sharing mutable integer words.
// Nil remains nil; a defined zero is a new non-nil value.
//
// Inputs:
//   - r may be nil or any caller-modified valid big.Rat, borrowed read-only.
//
// Complexity:
//   - O(k) time and space for k stored integer words, bounded on original results.
func cloneRat(r *big.Rat) *big.Rat {
	// Preserve absence without allocating a fabricated zero.
	if r == nil {
		return nil
	}
	// Set deep-copies the number; a Go value assignment of big.Rat would not suffice.
	return new(big.Rat).Set(r)
}
