// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook defines exact units and owning result carriers.
package orderbook

import "math/big"

const (
	// MaxLevels bounds each complete side, independently of feature depth.
	// Two maximal sides contain 2 MiB of level payload.
	MaxLevels = 65536
	// Method identifies the fixed mathematical snapshot protocol.
	// It does not identify the venue or certify source completeness.
	Method       = "orderbook-snapshot-v1"
	pollInterval = 256
	levelBytes   = 16
)

// Level represents one aggregated displayed price level.
// Both integer coordinates must be strictly positive at admission.
// Behavior highlights: value-only, no retained references.
// AI-Hints: executed trades and zero-quantity deletion deltas are not levels.
type Level struct {
	// PriceTick is the positive price coordinate in instrument ticks.
	PriceTick int64
	// VolumeLots is the positive displayed quantity in indivisible lots.
	VolumeLots uint64
}

// Metrics holds detached exact snapshot features and full-side metadata.
// Rational pointers belong exclusively to the caller of Metrics.
// Behavior highlights: depth affects prefix volumes and imbalance only.
// Notes: copying Metrics by value shares its rational pointers; call Metrics
// again for independent values. No rational pointer is shared with the snapshot.
// Complexity: O(1) bounded-width storage.
type Metrics struct {
	// BestBid is the highest admitted bid.
	BestBid Level
	// BestAsk is the lowest admitted ask.
	BestAsk Level
	// BidCount is the full number of bid levels.
	BidCount int
	// AskCount is the full number of ask levels.
	AskCount int
	// Depth is the requested common aggregation prefix.
	Depth int
	// BidLots is the checked sum of the first Depth bids.
	BidLots uint64
	// AskLots is the checked sum of the first Depth asks.
	AskLots uint64
	// SpreadTicks is the strictly positive best ask minus best bid.
	SpreadTicks int64
	// Mid is the exact arithmetic mean of best prices, in ticks.
	Mid *big.Rat
	// WeightedMid is the exact opposite-side weighted best-price mean, in ticks.
	// It is not a learned Markov micro-price.
	WeightedMid *big.Rat
	// Imbalance is the signed prefix volume difference divided by combined volume.
	Imbalance *big.Rat
}

// SnapshotResult owns a fully validated immutable book and its prefix sums.
// Only Analyze constructs an initialized result; the zero value is invalid.
// Implementation: full validation, checked aggregation, detached publication.
// Behavior highlights: all ranks remain available regardless of depth.
// Errors: nil and zero receivers are classified separately by access methods.
// Determinism: input rank order is preserved exactly.
// Complexity: O(nb+na) retained storage, O(1) rank access.
// Notes: concurrent reads are safe; do not overwrite a shared result object.
// AI-Hints: never treat a snapshot as proof of executable or synchronized depth.
type SnapshotResult struct {
	bids, asks       []Level
	depth            int
	bidLots, askLots uint64
}
