// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import "math/big"

// midpoint2 writes the sum in wide integers before any addition.
func midpoint2(dst *big.Int, q Quote) {
	var ask big.Int
	dst.SetInt64(q.BidTick)
	dst.Add(dst, ask.SetInt64(q.AskTick))
}

// signedDiff writes an exact signed double-tick difference.
func signedDiff(dst, a, b *big.Int, side Side) {
	dst.Sub(a, b)
	if side == Sell {
		dst.Neg(dst)
	}
}

// weightedAdd uses caller-local scratch; the accumulated magnitude is below 2^128.
func weightedAdd(sum, value, weight, scratch *big.Int) {
	scratch.Mul(value, weight)
	sum.Add(sum, scratch)
}

// average converts a double-tick sum to ticks per lot without narrowing the denominator.
func average(sum *big.Int, lots uint64) *big.Rat {
	if lots == 0 {
		return nil
	}
	var den big.Int
	den.SetUint64(lots)
	den.Lsh(&den, 1)
	return new(big.Rat).SetFrac(sum, &den)
}

// cloneRat preserves absence and copies the underlying integer words.
func cloneRat(r *big.Rat) *big.Rat {
	if r == nil {
		return nil
	}
	return new(big.Rat).Set(r)
}
