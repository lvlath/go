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

// available computes the independently rounded capacity of one displayed level.
// Splitting the quantity before multiplication preserves the full uint64 domain.
//
// Implementation:
//   - Stage 1: interpret the admitted basis-point rate as an unsigned integer.
//   - Stage 2: write q=FullBPS*u+v, with 0<=v<FullBPS.
//   - Stage 3: return u*bps+floor(v*bps/FullBPS); no cross-level state.
//
// Behavior highlights:
//   - FullBPS returns q exactly; smaller rates never exceed q.
//   - The quotient product is at most q and the remainder product is below 1e8.
//
// Inputs:
//   - q: displayed whole lots, including MaxUint64.
//   - bps: already validated integer participation in [1, FullBPS].
//
// Returns:
//   - uint64: exact floor(q*bps/FullBPS), potentially zero.
//
// Errors:
//   - None after request admission; neither product nor the sum can overflow.
//
// Determinism:
//   - Pure integer arithmetic for each independent rank.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation or remainder state.
//
// AI-Hints:
//   - Multiplying q*bps directly can overflow even at 1% participation.
//   - Discard the fractional allowance locally; aggregating before flooring changes the model.
func available(q uint64, bps uint16) uint64 {
	// Split q into its quotient and bounded remainder in the BPS radix.
	base, rate := uint64(FullBPS), uint64(bps)
	// The quotient term is <= q; the remainder product is < FullBPS squared.
	// Their sum equals the requested floor and is <= q, so no uint64 wraps.
	return (q/base)*rate + (q%base)*rate/base
}

// amount stores an unsigned exact nominal in two machine-independent words.
// For admitted sweeps its high word never needs the 64th significant bit.
type amount struct {
	// hi is the most significant word; its top bit remains zero on admitted input.
	hi uint64
	// lo contains the low 64 bits, including any exact low-word wrap and carry.
	lo uint64
}

// add accumulates one positive selected price-lot product without narrowing.
// The two-word sum is committed only after both carry and width checks succeed.
//
// Implementation:
//   - Stage 1: form price*lots with bits.Mul64, retaining high and low words.
//   - Stage 2: add the low word and propagate exactly one carry to the high word.
//   - Stage 3: reject a carry beyond 128 bits or a high word requiring bit 127.
//
// Behavior highlights:
//   - The admitted maximum is (2^63-1)*(2^64-1), strictly below 2^127.
//   - Any intermediate wrap of the low word is captured by its carry.
//
// Inputs:
//   - a: local accumulator, initialized to zero for each walk.
//   - price: positive tick proven <= MaxInt64 before conversion.
//   - lots: positive selected quantity; cumulative taken lots fit uint64.
//
// Returns:
//   - error: nil after an exact commit; ErrResource leaves a unchanged.
//
// Errors:
//   - ErrResource: defensive carry or width failure, unreachable on admitted inputs.
//
// Determinism:
//   - Exact unsigned two-word arithmetic in original rank order.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation in the walk.
//
// AI-Hints:
//   - The low word alone is not the cost of a large modeled consumption.
//   - Never use a float64 price accumulator or discard the carry on a wide product.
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

// publishAmounts finalizes the three independently owned exact-number fields.
// It preserves the distinction between a defined zero nominal and absent prices.
//
// Implementation:
//   - Stage 1: reconstruct high*2^64+low as a nonnegative big.Int.
//   - Stage 2: when Taken>0, construct the exact rational Notional/Taken.
//   - Stage 3: subtract the original best ask for Buy, or subtract VWAP from best bid.
//
// Behavior highlights:
//   - Zero consumption produces a non-nil zero integer and nil price rationals.
//   - CostFromBest uses the source's original rank zero, even when it yielded no part.
//
// Inputs:
//   - r: newly allocated, unpublished Result with admitted Taken and nil number fields.
//   - a: exact nominal of the completed walk, at most 127 significant bits.
//   - best: original positive best tick of the matching side.
//   - side: admitted Buy or Sell direction.
//
// Returns:
//   - Updates only r.Notional, r.VWAP and r.CostFromBest; no retained source storage.
//
// Errors:
//   - None on admitted inputs; the positive denominator is proven by Taken>0.
//
// Determinism:
//   - Canonical reduced rational values; no rounded intermediate prices.
//
// Complexity:
//   - Time O(1), Space O(1) relative to book length, with bounded-width math/big objects.
//
// Notes:
//   - SetFrac copies operands into the rational representation. Reusing local
//     integers is safe; copying a populated big.Int or big.Rat by value is not.
//
// AI-Hints:
//   - Do not derive the cost baseline from the first emitted part or add the spread.
//   - Never convert Notional through uint64 unless an explicit bound proves it fits.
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
