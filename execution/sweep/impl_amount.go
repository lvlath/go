// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep implements exact participation and nominal arithmetic.
// This file owns the bounded integer accumulator and rational publication.
package sweep

import (
	"math/big"
	"math/bits"
)

const (
	// amountWordBits fixes the radix of the two-word unsigned accumulator.
	amountWordBits = 64
	// notionalHighBits bounds the high word of a 127-bit nominal.
	notionalHighBits = 63
)

// available divides before multiplying; both terms sum to at most q.
// Inputs: q in the full uint64 domain, bps already admitted in [1,FullBPS].
// Returns: exact floor(q*bps/FullBPS), independently for this rank.
// Complexity: O(1) word arithmetic; no allocation or remainder state.
// AI-Hints: multiplying q*bps directly can overflow even at 1% participation.
func available(q uint64, bps uint16) uint64 {
	// Split q into its quotient and bounded remainder in the BPS radix.
	base, rate := uint64(FullBPS), uint64(bps)
	// The quotient term is <= q; the remainder product is < FullBPS squared.
	// Their sum equals the requested floor and is <= q, so no uint64 wraps.
	return (q/base)*rate + (q%base)*rate/base
}

// amount stores an unsigned exact nominal in two machine-independent words.
// For admitted sweeps its high word never needs the 64th significant bit.
type amount struct{ hi, lo uint64 }

// add widens the product and checks both carry and the 127-bit bound.
// Inputs: positive price and selected lots; cumulative lots do not exceed uint64.
// Returns: ErrResource if a defensive invariant check fails; no truncated commit.
// Complexity: O(1) arithmetic, no allocation in the walk.
// AI-Hints: the low word alone does not represent the cost of a large fill.
func (a *amount) add(price, lots uint64) error {
	// Form the exact 128-bit product before adding either word to the accumulator.
	hi, lo := bits.Mul64(price, lots)
	// Transfer the low-word carry to the high-word addition exactly once.
	lo, carry := bits.Add64(a.lo, lo, 0)
	hi, carry = bits.Add64(a.hi, hi, carry)
	// The total price bound times total quantity proves this cannot fail on valid input.
	if carry != 0 || hi>>notionalHighBits != 0 {
		return ErrResource
	}
	// Commit only a fully representable nominal.
	a.hi, a.lo = hi, lo
	return nil
}

// publishAmounts creates independent exact values, with no price for zero lots.
// Inputs: a new result, exact nominal, original best tick and admitted direction.
// Returns: updates only the new result's three exact-number fields.
// Complexity: O(1) in book length with bounded-width math/big operations.
// Notes: SetFrac copies operands; no mutable reference is retained across calls.
// AI-Hints: use original rank zero, not the first emitted part, as the baseline.
func publishAmounts(r *Result, a amount, best int64, side Side) {
	// Reconstruct the unsigned integer as high*2^64+low, with no narrowing.
	var low big.Int
	r.Notional = new(big.Int).SetUint64(a.hi)
	r.Notional.Lsh(r.Notional, amountWordBits)
	r.Notional.Add(r.Notional, low.SetUint64(a.lo))
	// Zero consumption has a defined nominal but no execution price.
	if r.Taken == 0 {
		return
	}
	// Use the full unsigned quantity for the exact positive denominator.
	var denom big.Int
	r.VWAP = new(big.Rat).SetFrac(r.Notional, denom.SetUint64(r.Taken))
	// Independent rational receivers prevent cross-field mutation aliasing.
	base := new(big.Rat).SetInt64(best)
	r.CostFromBest = new(big.Rat)
	if side == Buy {
		// Buying above the original best ask is adverse.
		r.CostFromBest.Sub(r.VWAP, base)
	} else {
		// Selling below the original best bid is adverse.
		r.CostFromBest.Sub(base, r.VWAP)
	}
}
