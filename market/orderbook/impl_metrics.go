// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook constructs exact rational features from immutable integers.
package orderbook

import "math/big"

// computeMetrics uses fresh local integers and independent rational outputs.
func computeMetrics(r *SnapshotResult) Metrics {
	b, a := r.bids[0], r.asks[0]
	var bp, ap, u, v, B, A, num, den, left, right big.Int
	bp.SetInt64(b.PriceTick)
	ap.SetInt64(a.PriceTick)
	u.SetUint64(b.VolumeLots)
	v.SetUint64(a.VolumeLots)
	B.SetUint64(r.bidLots)
	A.SetUint64(r.askLots)
	// The price sum may exceed int64; widen before adding.
	num.Add(&bp, &ap)
	den.SetInt64(2)
	mid := new(big.Rat).SetFrac(&num, &den)
	// Opposite-side weights are exclusively the best-level lots.
	left.Mul(&ap, &u)
	right.Mul(&bp, &v)
	num.Add(&left, &right)
	den.Add(&u, &v)
	weighted := new(big.Rat).SetFrac(&num, &den)
	// Signed difference and 65-bit combined volume never narrow to machine ints.
	num.Sub(&B, &A)
	den.Add(&B, &A)
	imbalance := new(big.Rat).SetFrac(&num, &den)
	// SetFrac owns its rational representation; reusing local integers is safe.
	// Crossing was checked before publication; positive ticks bound the spread.
	return Metrics{BestBid: b, BestAsk: a, BidCount: len(r.bids), AskCount: len(r.asks), Depth: r.depth, BidLots: r.bidLots, AskLots: r.askLots, SpreadTicks: a.PriceTick - b.PriceTick, Mid: mid, WeightedMid: weighted, Imbalance: imbalance}
}
