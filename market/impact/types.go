// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import "math/big"

const (
	// MaxFills bounds the admitted ledger to 65,536 entries.
	// It limits rows rather than total executed lots.
	MaxFills = 65536
	// Method identifies the exact filled-only attribution contract.
	// It is independent of source revision and horizon.
	Method       = "filled-markout-asof-v1"
	contextBlock = 128
	rowBytes     = 64 // conservative row payload bound on supported 32/64-bit Go targets
)

// Side identifies the economic direction of a single order.
// Only Buy and Sell are admitted.
type Side uint8

const (
	// Buy assigns positive sign to price differences.
	Buy Side = 1
	// Sell assigns negative sign to price differences.
	Sell Side = 2
)

// Status describes observation readiness, not execution success.
// All three statuses represent confirmed fills.
type Status uint8

const (
	// Pending means the horizon exceeds the knowledge cut.
	Pending Status = 1
	// Missing means the horizon elapsed without an admitted quote.
	Missing Status = 2
	// Matched means a valid quote was supplied at the horizon.
	Matched Status = 3
)

// Quote is an externally selected two-sided observation.
// Both clocks use the same nonnegative nanosecond scale.
type Quote struct {
	// EventNS is the market observation time.
	EventNS int64
	// AvailableNS is the time the observation became known.
	AvailableNS int64
	// BidTick is the positive best bid on the common grid.
	BidTick int64
	// AskTick is the best ask, strictly above BidTick.
	AskTick int64
}

// Order fixes the intention and decision-time reference.
// Zero value is invalid; cancellation of unfilled lots does not change Lots.
type Order struct {
	// Side selects the sign convention.
	Side Side
	// Lots is the original positive intended quantity.
	Lots uint64
	// DecisionNS is the inclusive decision boundary.
	DecisionNS int64
	// Reference is the quote known at DecisionNS.
	Reference Quote
}

// Fill is one confirmed execution in delivery sequence.
// The caller owns identity deduplication and quote selection.
type Fill struct {
	// Sequence is positive and strictly increasing within the ledger.
	Sequence uint64
	// EventNS is the execution time, not necessarily ordered across fills.
	EventNS int64
	// AvailableNS is the confirmation time, nondecreasing across fills.
	AvailableNS int64
	// PriceTick is the positive confirmed execution price.
	PriceTick int64
	// Lots is the positive confirmed quantity.
	Lots uint64
	// HasMark declares whether a horizon quote is present.
	HasMark bool
	// Mark is zero when HasMark is false; otherwise it is known by DueNS.
	Mark Quote
}

// Options sets an explicit closed knowledge cut and horizon.
// No defaults or implicit clock conversion are applied.
type Options struct {
	// HorizonNS is strictly positive.
	HorizonNS int64
	// MaxAgeNS is nonnegative and strictly smaller than HorizonNS.
	MaxAgeNS int64
	// CutNS is the inclusive nonnegative report boundary.
	CutNS int64
}

// Row reports one fill's exact per-lot price differences in ticks.
// Each nonnil rational is independently owned; nil means undefined.
type Row struct {
	// Index is the original zero-based ledger position.
	Index int
	// Sequence identifies the original execution sequence.
	Sequence uint64
	// Lots is the confirmed weight.
	Lots uint64
	// DueNS is the checked execution time plus horizon.
	DueNS int64
	// Status specifies horizon readiness.
	Status Status
	// Cost is signed execution price minus decision midpoint.
	Cost *big.Rat
	// Move is signed horizon midpoint minus decision midpoint; matched only.
	Move *big.Rat
	// Markout is signed horizon midpoint minus execution price; matched only.
	Markout *big.Rat
}

// Result separates all filled lots from jointly observed lots.
// Rows and rationals belong to the caller; concurrent mutation is unsupported.
// A successful empty ledger has nil Rows and nil averages. Errors publish no result.
type Result struct {
	// FilledLots counts every confirmed lot.
	FilledLots uint64
	// RemainingLots counts unexecuted intention, including canceled quantity.
	RemainingLots uint64
	// PendingLots counts lots whose horizon has not elapsed.
	PendingLots uint64
	// MissingLots counts elapsed lots without an observation.
	MissingLots uint64
	// MatchedLots counts jointly observed lots.
	MatchedLots uint64
	// CostAll averages Cost over FilledLots.
	CostAll *big.Rat
	// CostMatched averages Cost over MatchedLots.
	CostMatched *big.Rat
	// MoveMatched averages Move over MatchedLots.
	MoveMatched *big.Rat
	// MarkoutMatched averages Markout over MatchedLots.
	MarkoutMatched *big.Rat
	// Rows preserves input order; At provides detached copies.
	Rows []Row
}
