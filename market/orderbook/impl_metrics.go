// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook constructs exact rational features from immutable integers.
// This file owns the only numerical kernel for Mid, WeightedMid and Imbalance.
package orderbook

import "math/big"

// computeMetrics uses fresh local integers and independent rational outputs.
// The admitted book guarantees positive denominators and a representable spread.
//
// Implementation:
//   - Stage 1: read rank zero and widen price and lot operands separately.
//   - Stage 2: construct M=(a+b)/2, W=(a*u+b*v)/(u+v) and I=(B-A)/(B+A).
//   - Stage 3: publish fresh reduced fractions and scalar full-side metadata.
//
// Behavior highlights:
//   - Price sums may exceed int64; lot sums may require 65 bits and W numerator 128 bits.
//   - The imbalance difference is signed even though stored lots are unsigned.
//
// Inputs:
//   - r: validated initialized immutable snapshot; caller access guard has succeeded.
//
// Returns:
//   - Metrics with independent non-nil rationals and positive denominators.
//
// Errors:
//   - None for admitted inputs; no new numerical range restriction is introduced.
//
// Determinism:
//   - Exact integer arithmetic and canonical fraction reduction, no floating rounding.
//
// Complexity:
//   - O(1) in book length; bounded integer widths and fresh rational allocations.
//
// Notes:
//   - SetFrac copies numerator and denominator into its own rational representation.
//   - Local big.Int values may be reused after each SetFrac; never copy an initialized Rat by value.
//
// AI-Hints:
//   - W uses opposite-side best-level weights, not the K-prefix totals.
//   - Do not cache returned mutable rational pointers or replace exact arithmetic with float64.
func computeMetrics(r *SnapshotResult) Metrics {
	// Full admission guarantees rank zero on both sides, without another scan.
	b, a := r.bids[0], r.asks[0]
	// Keep every mutable wide integer local to this call for concurrent-reader isolation.
	var bp, ap, u, v, B, A, num, den, left, right big.Int
	// Widen signed positive prices before their addition or multiplication.
	bp.SetInt64(b.PriceTick)
	ap.SetInt64(a.PriceTick)
	// Preserve the complete uint64 domain; no intermediate signed conversion.
	u.SetUint64(b.VolumeLots)
	v.SetUint64(a.VolumeLots)
	// Prefix totals are separate operands used exclusively for depth imbalance.
	B.SetUint64(r.bidLots)
	A.SetUint64(r.askLots)
	// The price sum may exceed int64; widen before adding.
	num.Add(&bp, &ap)
	den.SetInt64(2)
	mid := new(big.Rat).SetFrac(&num, &den)
	// Opposite-side weights are exclusively the best-level lots.
	// A large best bid quantity moves W toward the best ask, not toward the bid.
	left.Mul(&ap, &u)
	right.Mul(&bp, &v)
	// Both products are exact; their sum may need all 128 numerator bits.
	num.Add(&left, &right)
	// Two positive uint64 operands can require a 65-bit denominator.
	den.Add(&u, &v)
	weighted := new(big.Rat).SetFrac(&num, &den)
	// Signed difference and 65-bit combined volume never narrow to machine ints.
	num.Sub(&B, &A)
	den.Add(&B, &A)
	// SetFrac normalizes a zero numerator to the canonical 0/1 representation.
	imbalance := new(big.Rat).SetFrac(&num, &den)
	// SetFrac owns its rational representation; reusing local integers is safe.
	// Crossing was checked before publication; positive ticks bound the spread.
	return Metrics{
		BestBid: b, BestAsk: a,
		BidCount: len(r.bids), AskCount: len(r.asks), Depth: r.depth,
		BidLots: r.bidLots, AskLots: r.askLots,
		SpreadTicks: a.PriceTick - b.PriceTick,
		Mid:         mid, WeightedMid: weighted, Imbalance: imbalance,
	}
}
