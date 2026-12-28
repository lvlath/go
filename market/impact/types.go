// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact defines the exact units and owning report carriers.
// This file fixes the public value domains, readiness partition and nil-state convention.
package impact

import "math/big"

const (
	// MaxFills bounds the admitted ledger to 65,536 entries.
	// It limits rows rather than total executed lots.
	MaxFills = 65536
	// Method identifies the exact filled-only attribution contract.
	// It is independent of source revision and horizon.
	Method = "filled-markout-asof-v1"
	// contextBlock bounds logical work between polls in both linear passes.
	contextBlock = 128
	// rowBytes conservatively bounds the structural row payload on 32/64-bit Go targets.
	// Rational objects, their integer words and allocator overhead are additional.
	rowBytes = 64
)

// Side identifies the economic direction of a single order.
// Only Buy and Sell are admitted.
//
// Implementation:
//   - admit the enumerator before checking order clocks; apply its sign to wide differences.
//
// Behavior highlights:
//   - Buy uses +1; Sell uses -1. Quantities are never signed.
//
// Inputs:
//   - only Buy and Sell are admitted; zero has no default meaning.
//
// Returns:
//   - a fixed sign convention, not a matching-side or aggressor classifier.
//
// Errors:
//   - Measure returns ErrOrder for every other value.
//
// Determinism:
//   - identical prices and opposite Side yield opposite defined metrics.
//
// Complexity:
//   - O(1) selection, no allocation.
//
// Notes:
//   - separate buy and sell intentions; do not combine their lots in one Order.
//
// AI-Hints:
//   - do not reverse the sign of Markout to the counterparty convention.
type Side uint8

const (
	// Buy assigns positive sign to price differences.
	// Positive cost is adverse to a buyer.
	Buy Side = 1
	// Sell assigns negative sign to price differences.
	// Positive cost is adverse to a seller.
	Sell Side = 2
)

// Status describes observation readiness, not execution success.
// All three statuses represent confirmed fills.
//
// Implementation:
//   - compare DueNS to CutNS, then inspect the admitted HasMark flag.
//
// Behavior highlights:
//   - an invalid witness is rejected before any status is emitted.
//
// Inputs:
//   - derived from the validated row and explicit Options, never chosen by the caller.
//
// Returns:
//   - exactly Pending, Missing or Matched on each successful row.
//
// Errors:
//   - Measure returns no status on failure.
//
// Determinism:
//   - temporal readiness precedes presence; original row order remains unchanged.
//
// Complexity:
//   - O(1) time and space per row.
//
// Notes:
//   - zero is not a published status; missing observations are not zero movements.
//
// AI-Hints:
//   - never classify stale, future or crossed supplied quotes as Missing.
type Status uint8

const (
	// Pending means the horizon exceeds the knowledge cut.
	// The fill is confirmed, but its mark cannot be admitted yet.
	Pending Status = 1
	// Missing means the horizon elapsed without an admitted quote.
	// The caller retains the reason for observation loss.
	Missing Status = 2
	// Matched means a valid quote was supplied at the horizon.
	// Cost, Move and Markout are all defined, including exact zero.
	Matched Status = 3
)

// Quote is an externally selected two-sided observation.
// Both clocks use the same nonnegative nanosecond scale.
//
// Implementation:
//   - the adapter selects a witness; Measure checks its clocks, age, then prices.
//
// Behavior highlights:
//   - exact midpoint may be a half tick, including at the top of int64.
//
// Inputs:
//   - 0 <= EventNS <= AvailableNS <= boundary; age <= MaxAgeNS; 0 < BidTick < AskTick.
//
// Returns:
//   - a scalar witness borrowed by value; no source buffer is retained.
//
// Errors:
//   - ErrClock for time or age, ErrQuote for invalid bid/ask or absent-mark payload.
//
// Determinism:
//   - no sorting, midpoint rounding or replacement with a more recent observation.
//
// Complexity:
//   - O(1) validation and storage.
//
// Notes:
//   - source, instrument, grid, revision and ordering at equal times are external.
//
// AI-Hints:
//   - a quote can be recent by delivery time but stale by event time.
type Quote struct {
	// EventNS is the market observation time.
	// Age is measured from this clock, not from delivery.
	EventNS int64
	// AvailableNS is the time the observation became known.
	// It must not exceed the decision or horizon boundary.
	AvailableNS int64
	// BidTick is the positive best bid on the common grid.
	// Locked and crossed quotes are invalid.
	BidTick int64
	// AskTick is the best ask, strictly above BidTick.
	// The midpoint is the arithmetic mean, not volume weighted.
	AskTick int64
}

// Order fixes the intention and decision-time reference.
// Zero value is invalid; cancellation of unfilled lots does not change Lots.
//
// Implementation:
//   - admit Side and Lots, then DecisionNS and the reference clocks/prices.
//
// Behavior highlights:
//   - the decision midpoint is common to every fill, even delayed ones.
//
// Inputs:
//   - positive intended lots, named side, decision in [0,CutNS], admissible Reference.
//
// Returns:
//   - one report anchored to this intention; no state of an exchange order is inferred.
//
// Errors:
//   - ErrOrder, ErrClock or ErrQuote in the stated order after options admission.
//
// Determinism:
//   - reference is fixed for all rows in both passes.
//
// Complexity:
//   - O(1) time and space for admission.
//
// Notes:
//   - RemainingLots includes canceled unexecuted lots, not an open position.
//
// AI-Hints:
//   - do not update the reference to a later quote after observing fills.
type Order struct {
	// Side selects the sign convention.
	// It does not change the positive quantity domain.
	Side Side
	// Lots is the original positive intended quantity.
	// It is the cap on the total confirmed ledger weight.
	Lots uint64
	// DecisionNS is the inclusive decision boundary.
	// All fill events and the knowledge cut must be at or after it.
	DecisionNS int64
	// Reference is the quote known at DecisionNS.
	// It is checked against the same age policy as present marks.
	Reference Quote
}

// Fill is one confirmed execution in delivery sequence.
// The caller owns identity deduplication and quote selection.
//
// Implementation:
//   - validate sequence, clocks, price/quantity, residual, due overflow and mark.
//
// Behavior highlights:
//   - event order may differ from delivery order; confirmation can follow DueNS.
//
// Inputs:
//   - positive Sequence/PriceTick/Lots; DecisionNS <= EventNS <= AvailableNS <= CutNS.
//
// Returns:
//   - one row retaining original index, sequence, lots, due time and exact attribution.
//
// Errors:
//   - ErrSequence, ErrClock, ErrFill, ErrOverfill, ErrOverflow or ErrQuote with row index.
//
// Determinism:
//   - strict increasing sequence and nondecreasing delivery time, without sorting.
//
// Complexity:
//   - O(1) value storage and admission work per fill.
//
// Notes:
//   - all fields are scalar; HasMark=false requires Quote{}; future due forbids HasMark.
//
// AI-Hints:
//   - a sweep Part or a cumulative quantity delta is not a confirmed execution record.
type Fill struct {
	// Sequence is positive and strictly increasing within the ledger.
	// Gaps are allowed; exchange-ID deduplication belongs to the adapter.
	Sequence uint64
	// EventNS is the execution time, not necessarily ordered across fills.
	// It is the only anchor for computing DueNS.
	EventNS int64
	// AvailableNS is the confirmation time, nondecreasing across fills.
	// It may exceed DueNS but must not exceed CutNS.
	AvailableNS int64
	// PriceTick is the positive confirmed execution price.
	// It is an integer tick, not a midpoint or monetary amount.
	PriceTick int64
	// Lots is the positive confirmed quantity.
	// It weights every defined metric for this row.
	Lots uint64
	// HasMark declares whether a horizon quote is present.
	// True is forbidden before DueNS; absence never imputes a value.
	HasMark bool
	// Mark is zero when HasMark is false; otherwise it is known by DueNS.
	// Its source clocks and price grid are validated when present.
	Mark Quote
}

// Options sets an explicit closed knowledge cut and horizon.
// No defaults or implicit clock conversion are applied.
//
// Implementation:
//   - admit the complete explicit policy before examining the order or ledger.
//
// Behavior highlights:
//   - right boundaries are inclusive; zero age requires an exact-time witness.
//
// Inputs:
//   - HorizonNS > 0, 0 <= MaxAgeNS < HorizonNS and CutNS >= 0.
//
// Returns:
//   - a value policy for one Measure invocation; no shared state or defaults.
//
// Errors:
//   - ErrOptions if any policy bound fails.
//
// Determinism:
//   - fixed horizon, age and cut; no implicit wall-clock reads.
//
// Complexity:
//   - O(1) validation and storage.
//
// Notes:
//   - different horizons require separately paired marks and explicit age policies.
//
// AI-Hints:
//   - do not use CutNS as the mark boundary or a later confirmation as the deadline.
type Options struct {
	// HorizonNS is strictly positive.
	// Its addition to every event must be representable in int64.
	HorizonNS int64
	// MaxAgeNS is nonnegative and strictly smaller than HorizonNS.
	// Age equality is admitted; zero requires exact boundary times.
	MaxAgeNS int64
	// CutNS is the inclusive nonnegative report boundary.
	// It does not move the deadline of an individual horizon quote.
	CutNS int64
}

// Row reports one fill's exact per-lot price differences in ticks.
// Each nonnil rational is independently owned; nil means undefined.
//
// Implementation:
//   - retain scalar provenance; publish Cost and optional matched rationals.
//
// Behavior highlights:
//   - Move = Cost + Markout exactly whenever Status is Matched.
//
// Inputs:
//   - constructed from one admitted Fill and common decision reference.
//
// Returns:
//   - caller-owned evidence; At returns independent copies of its rational pointers.
//
// Errors:
//   - no row is published if Measure fails; At classifies nil receiver and invalid index.
//
// Determinism:
//   - original input index and exact reduced rational values.
//
// Complexity:
//   - O(1) retained payload and bounded number widths per unmodified row.
//
// Notes:
//   - shallow value copies alias rationals; nil is undefined, 0/1 is defined.
//
// AI-Hints:
//   - do not substitute zero for missing Move or Markout in aggregation.
type Row struct {
	// Index is the original zero-based ledger position.
	// No compaction or chronological reordering changes it.
	Index int
	// Sequence identifies the original execution sequence.
	// Join it to the retained source record for full audit provenance.
	Sequence uint64
	// Lots is the confirmed weight.
	// The same weight participates in all defined matched metrics.
	Lots uint64
	// DueNS is the checked execution time plus horizon.
	// It is independent of the confirmation time.
	DueNS int64
	// Status specifies horizon readiness.
	// It is not a statement about execution success or profitability.
	Status Status
	// Cost is signed execution price minus decision midpoint.
	// Always non-nil on a published row, in ticks per lot.
	Cost *big.Rat
	// Move is signed horizon midpoint minus decision midpoint; matched only.
	// Nil means no admissible horizon observation, not zero motion.
	Move *big.Rat
	// Markout is signed horizon midpoint minus execution price; matched only.
	// Positive favors the executing side; not counterparty markout.
	Markout *big.Rat
}

// Result separates all filled lots from jointly observed lots.
// Rows and rationals belong to the caller; concurrent mutation is unsupported.
// A successful empty ledger has nil Rows and nil averages. Errors publish no result.
// Implementation:
//   - Stage 1: allocate rows only after complete admission.
//   - Stage 2: accumulate four exact numerators and mutually exclusive status weights.
//   - Stage 3: publish independent rationals using their corresponding lot denominators.
//
// Behavior highlights:
//   - FilledLots + RemainingLots equals intended lots; the three status counts sum to FilledLots.
//   - CostAll is defined iff FilledLots > 0; all other averages iff MatchedLots > 0.
//
// Inputs:
//   - constructed by Measure or its explicit policy facades; a zero value is not an audit.
//
// Returns:
//   - caller-owned rows and numbers; no reference to the input ledger survives.
//
// Errors:
//   - Measure returns nil on failure; At returns ErrNilResult or ErrIndex.
//
// Determinism:
//   - original delivery order and exact population-weighted reduced fractions.
//
// Complexity:
//   - O(n) retained space; At O(1) for bounded original values; IsNil O(1).
//
// Notes:
//   - direct writes and shallow copies can invalidate or share evidence; concurrent mutation is unsupported.
//
// Nilability:
//   - IsNil checks pointer identity only, including a typed nil behind an interface.
//
// AI-Hints:
//   - Never combine CostAll with MarkoutMatched unless the populations coincide;
//
// use At when modifying an individual audit row and retain original source records externally.
type Result struct {
	// FilledLots counts every confirmed lot.
	// It is the denominator population for CostAll.
	FilledLots uint64
	// RemainingLots counts unexecuted intention, including canceled quantity.
	// It cannot be interpreted as a current position.
	RemainingLots uint64
	// PendingLots counts lots whose horizon has not elapsed.
	// Included in FilledLots and CostAll.
	PendingLots uint64
	// MissingLots counts elapsed lots without an observation.
	// Included in FilledLots and CostAll, excluded from matched means.
	MissingLots uint64
	// MatchedLots counts jointly observed lots.
	// The exact common denominator weight for all three matched means.
	MatchedLots uint64
	// CostAll averages Cost over FilledLots.
	// Nil iff FilledLots is zero; positive is adverse.
	CostAll *big.Rat
	// CostMatched averages Cost over MatchedLots.
	// Nil iff MatchedLots is zero; never use the all-filled mean instead.
	CostMatched *big.Rat
	// MoveMatched averages Move over MatchedLots.
	// Equals CostMatched + MarkoutMatched whenever defined.
	MoveMatched *big.Rat
	// MarkoutMatched averages Markout over MatchedLots.
	// Positive favors the executing side; not realized profit.
	MarkoutMatched *big.Rat
	// Rows preserves input order; At provides detached copies.
	// Nil for an admitted empty ledger; direct mutation is caller-owned.
	Rows []Row
}

// IsNil reports whether r is a nil pointer, including behind an interface.
// It implements the structural Nilable convention without importing graph/core.
//
// Implementation:
//   - compare the receiver with nil without reading fields.
//
// Behavior highlights:
//   - a non-nil empty or zero-value result is not nil.
//
// Inputs:
//   - any *Result, including a typed nil pointer.
//
// Returns:
//   - true exactly when the receiver is nil.
//
// Errors:
//   - none.
//
// Determinism:
//   - pure pointer identity; no state or context is consulted.
//
// Complexity:
//   - O(1) time and space, no allocation.
//
// Notes:
//   - this does not certify report readiness, provenance or field integrity.
//
// AI-Hints:
//   - check the actual error and population weights separately from IsNil.
func (r *Result) IsNil() bool {
	// Avoid dereferencing even when the pointer is stored in a non-nil interface.
	return r == nil
}
