// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook defines exact units and owning result carriers.
// This file fixes resource limits, mathematical field meanings and nilability.
package orderbook

import "math/big"

const (
	// MaxLevels bounds each complete side, independently of feature depth.
	// Analyze rejects larger sides before scanning rows or allocating a snapshot.
	// Two maximal sides contain exactly 2 MiB of level payload, excluding metadata.
	MaxLevels = 65536

	// Method identifies the fixed mathematical snapshot protocol.
	// Persist it with the explicit feature depth, source and instrument-grid revision.
	// It does not identify the venue or certify source completeness.
	Method = "orderbook-snapshot-v1"

	// pollInterval bounds work between cancellation checks in each linear phase.
	pollInterval = 256
	// levelBytes is the payload width of one int64 tick and one uint64 lot count.
	levelBytes = 16
	// bidSide and askSide are stable diagnostic labels, not classification keys.
	bidSide = "bid"
	askSide = "ask"
)

// Level represents one aggregated displayed price level on the caller's grid.
// Both integer coordinates must be strictly positive at admission.
//
// Implementation:
//   - Stage 1: the adapter converts exact source decimals into integer ticks and lots.
//   - Stage 2: Analyze checks each supplied row and its strict price order.
//   - Stage 3: admitted scalar values are copied into owned rank storage.
//
// Behavior highlights:
//   - Value-only record: no pointers, timestamps, execution IDs or queue positions.
//
// Inputs:
//   - PriceTick: positive int64 coordinate; VolumeLots: positive uint64 quantity.
//
// Returns:
//   - Bid and Ask return detached Level values; the zero value is not an admitted level.
//
// Errors:
//   - Analyze rejects nonpositive ticks with ErrPrice and zero lots with ErrVolume.
//
// Determinism:
//   - Comparison is by integer tick; repeated prices on one side are invalid.
//
// Complexity:
//   - Time O(1) per row per pass, Space O(1), 16 bytes of level payload.
//
// Notes:
//   - The caller supplies one consistent instrument, grid and observation cut.
//
// AI-Hints:
//   - Executed trades and zero-quantity deletion deltas are not admitted displayed levels.
//   - Do not silently round off-grid quantities or sort malformed snapshots here.
type Level struct {
	// PriceTick is the positive price coordinate in instrument ticks.
	// It is not a currency value until interpreted with the caller's tick size.
	PriceTick int64
	// VolumeLots is the positive displayed quantity in indivisible lots.
	// Zero denotes invalid snapshot input, not a retained cancellation delta.
	VolumeLots uint64
}

// Metrics holds detached exact snapshot features and full-side metadata.
// Rational pointers belong exclusively to the caller of this Metrics invocation.
//
// Implementation:
//   - Stage 1: recover best levels, full counts and stored prefix totals.
//   - Stage 2: widen integers before calculating M, W and I via exact fractions.
//   - Stage 3: publish independent normalized rationals with scalar metadata.
//
// Behavior highlights:
//   - Depth affects prefix volumes and Imbalance only, not Mid or WeightedMid.
//   - Mid and WeightedMid are strictly inside the spread; Imbalance lies in (-1,1).
//
// Inputs:
//   - Produced by SnapshotResult.Metrics from a fully admitted immutable snapshot.
//
// Returns:
//   - Three non-nil rational pointers on success, each with a positive denominator.
//
// Errors:
//   - The accessor returns a zero Metrics on ErrNilResult or ErrUninitialized.
//
// Determinism:
//   - Exact reduced rational values and metadata are fixed by the admitted book and K.
//
// Complexity:
//   - Time and Space O(1) in book length for bounded integer widths.
//
// Notes:
//   - Copying Metrics by value shares its rational pointers; call Metrics again for independence.
//   - Callers may mutate their own rationals, not a shared copy of the same Metrics.
//
// AI-Hints:
//   - Never substitute prefix totals for best-level weights or convert through float64.
//   - Use Counts for a rank-only workload instead of allocating these rational values.
type Metrics struct {
	// BestBid is the highest admitted bid; equal to Bid(0) on the owning snapshot.
	BestBid Level
	// BestAsk is the lowest admitted ask; equal to Ask(0) on the owning snapshot.
	BestAsk Level
	// BidCount is the full number of bid levels, including ranks outside Depth.
	BidCount int
	// AskCount is the full number of ask levels, independent of BidCount and Depth.
	AskCount int
	// Depth is the exact requested common aggregation prefix, never clamped.
	Depth int
	// BidLots is the checked sum of the first Depth bids, in integer lots.
	// It does not assert representability of the full-side sum.
	BidLots uint64
	// AskLots is the checked sum of the first Depth asks, in integer lots.
	// It is independently bounded by uint64, not by a combined-side limit.
	AskLots uint64
	// SpreadTicks is the strictly positive best ask minus best bid, in ticks.
	// The validated positive price range guarantees signed representability.
	SpreadTicks int64
	// Mid is the exact arithmetic mean of best prices, (a+b)/2 in ticks.
	// Fractional ticks are valid features, not necessarily executable prices.
	Mid *big.Rat
	// WeightedMid is the exact opposite-side weighted best-price mean in ticks.
	// With best lots u,v it is (a*u+b*v)/(u+v); it is not a learned Markov micro-price.
	WeightedMid *big.Rat
	// Imbalance is (B-A)/(B+A), a dimensionless signed prefix volume ratio.
	// A symmetric prefix produces canonical 0/1, not a missing-value sentinel.
	Imbalance *big.Rat
}

// SnapshotResult owns a fully validated immutable book and its prefix sums.
// Only Analyze and its AnalyzeL1 facade publish an initialized result.
//
// Implementation:
//   - Stage 1: admit complete sides and the explicit prefix, then compute checked totals.
//   - Stage 2: copy both arrays without retaining caller backing storage.
//   - Stage 3: publish after the final cancellation check; accessors only read private state.
//
// Behavior highlights:
//   - Every admitted rank remains available regardless of feature depth.
//   - No cached mutable big.Int or big.Rat state is retained.
//
// Inputs:
//   - Construct through Analyze or AnalyzeL1; the zero value is not an initialized snapshot.
//
// Returns:
//   - Counts and rank queries project scalar values; Metrics allocates fresh rationals.
//
// Errors:
//   - Accessors distinguish ErrNilResult, ErrUninitialized and, for ranks, ErrIndex.
//
// Determinism:
//   - Original best-to-worst input order and exact prefix totals are preserved.
//
// Complexity:
//   - Space O(nb+na); successful Counts and rank access take O(1) time without allocation.
//
// Notes:
//   - Concurrent reads are safe; do not overwrite a shared result object.
//   - Copying the result value shares private read-only arrays; no mutator exposes them.
//
// Nilability:
//   - IsNil implements the structural Nilable convention; it does not certify initialization.
//
// AI-Hints:
//   - Never treat a snapshot as proof of executable or synchronized depth.
//   - Do not sum arbitrary ranks in uint64 merely because the feature prefix fits.
type SnapshotResult struct {
	// bids and asks own exact-length immutable arrays, in their original rank order.
	bids, asks []Level
	// depth is positive only in a published initialized snapshot.
	depth int
	// bidLots and askLots are the independent checked prefix aggregates.
	bidLots, askLots uint64
}

// IsNil reports whether the receiver is a nil pointer, including behind an interface.
// A non-nil zero-value result still requires access validation and is not ready.
//
// Implementation:
//   - Stage 1: compare the receiver with nil, without dereferencing it.
//   - Stage 2: return the boolean directly without inspecting data or allocating.
//
// Behavior highlights:
//   - Implements the Nilable method set structurally, without importing graph/core.
//
// Inputs:
//   - r: any *SnapshotResult, including a typed nil pointer.
//
// Returns:
//   - bool: true only for a nil receiver.
//
// Errors:
//   - None; no numerical or readiness check is performed.
//
// Determinism:
//   - Pure receiver identity check, independent of data and context.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Nil-safe and side-effect-free, including for a zero-value receiver.
//
// AI-Hints:
//   - Use access errors, not IsNil alone, to establish that a snapshot is initialized.
func (r *SnapshotResult) IsNil() bool {
	// A non-nil pointer remains non-nil even if its private depth is zero.
	return r == nil
}
