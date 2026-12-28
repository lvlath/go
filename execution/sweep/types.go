// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep defines the exact request and owning witness carriers.
// This file fixes the method identity, direction, stop codes and units.
package sweep

import "math/big"

// Side selects the opposite side and its best-to-worst traversal order.
// It is an explicit execution direction, not a signed lot count.
//
// Implementation:
//   - Stage 1: admit Buy or Sell before other request fields.
//   - Stage 2: select the matching full snapshot side and its native rank order.
//   - Stage 3: use the corresponding inclusive limit and adverse-price sign.
//
// Behavior highlights:
//   - Buy uses ascending asks; Sell uses descending bids.
//
// Inputs:
//   - only the named Side constants are accepted; zero is invalid.
//
// Returns:
//   - the direction is consumed by Compute, never inferred from limits.
//
// Errors:
//   - ErrSide for every other value.
//
// Determinism:
//   - original rank order of the chosen side.
//
// Complexity:
//   - O(1) selection, no allocation.
//
// Notes:
//   - both directions use positive quantities and nonnegative nominal amounts.
//
// AI-Hints:
//   - never negate sell lots or walk the same side as the order direction.
type Side uint8

const (
	// Buy consumes ascending asks, beginning at the original best ask.
	// An enabled nominal budget is permitted only for this direction.
	Buy Side = 1
	// Sell consumes descending bids, beginning at the original best bid.
	// A positive nominal is modeled gross revenue, not a signed purchase amount.
	// A sell price floor admits equal or higher bids; budgets are not supported.
	Sell Side = 2
	// FullBPS represents full displayed participation (100%).
	// Every smaller admitted value rounds each rank independently against this base.
	// This constant is also the arithmetic denominator, not an implicit default.
	FullBPS uint16 = 10000
	// Method identifies the fixed mathematical sweep protocol.
	// Persist it with source revision, instrument grid and explicit Request externally.
	// It identifies the numerical law, not the venue, execution or data provenance.
	Method = "visible-depth-sweep-v1"
)

// Stop records why a successful sweep terminated.
// It distinguishes modeled completion from three distinct unmet-request states.
//
// Implementation:
//   - Stage 1: at each rank test the price gate before the affordability gate.
//   - Stage 2: after positive consumption test completion, then partial-level affordability.
//   - Stage 3: exhaust the side when no further rank exists.
//
// Behavior highlights:
//   - a rejecting rank counts as Checked; no virtual end rank exists.
//
// Inputs:
//   - derived by Compute, not supplied by the caller.
//
// Returns:
//   - one of Filled, PriceLimit, BudgetLimit or EndOfBook on success.
//
// Errors:
//   - failures publish no Stop because they publish no result.
//
// Determinism:
//   - fixed local transition order, not numeric enum priority.
//
// Complexity:
//   - O(1) decision per checked rank.
//
// Notes:
//   - zero is not an admitted successful status.
//
// AI-Hints:
//   - do not classify Remaining > 0 as an error or force BudgetLimit at book end.
type Stop uint8

const (
	// Filled means all requested lots were modeled.
	// Remaining is zero and no subsequent rank is checked.
	Filled Stop = 1
	// PriceLimit means a checked rank violated the inclusive price bound.
	// It wins over insufficient budget at that same rank.
	PriceLimit Stop = 2
	// BudgetLimit means a further lot was unaffordable at the relevant rank.
	// It is not emitted merely because the residual budget equals zero at book end.
	BudgetLimit Stop = 3
	// EndOfBook means all opposite-side ranks were checked with unmet quantity.
	// It includes the case where every rank rounded to zero available lots.
	EndOfBook Stop = 4
)

// Request specifies explicit execution constraints on one instrument grid.
// No field receives an implicit default; disabled constraints require zero values.
//
// Implementation:
//   - Stage 1: validate direction, quantity, participation, limit and budget in order.
//   - Stage 2: apply price, affordability and independent participation to each rank.
//   - Stage 3: cap positive consumption by remaining requested lots and optional budget.
//
// Behavior highlights:
//   - LimitTick is inclusive and direction-dependent; a zero enabled budget is valid.
//   - A budget is a nominal purchase ceiling, not an alternative quantity target.
//
// Inputs:
//   - value-only fields in ticks, lots, basis points and tick-lots.
//
// Returns:
//   - a validated Request is borrowed by value for a single Compute invocation.
//
// Errors:
//   - ErrSide, ErrQuantity, ErrParticipation, ErrLimit, ErrBudget in order.
//
// Determinism:
//   - no implicit policy selection, normalization or defaults.
//
// Complexity:
//   - O(1) validation and per-rank policy, O(1) value storage.
//
// Notes:
//   - caller owns unit conversion, actual execution and source identification.
//
// AI-Hints:
//   - budget must exclude or explicitly account for fees outside Compute;
//     do not convert an enabled zero budget to an unlimited request.
type Request struct {
	// Side selects the matching side and its deterministic price ordering.
	// Buy and Sell are the only accepted values.
	Side Side
	// Lots is the strictly positive requested quantity in integer lots.
	// It remains mandatory even when a nominal budget is enabled.
	Lots uint64
	// ParticipationBPS is the independent per-rank share in [1, FullBPS].
	// One percent is 100 bps; zero does not mean a default participation.
	ParticipationBPS uint16
	// UseLimit enables an inclusive adverse-price bound.
	// A disabled limit requires a zero LimitTick.
	UseLimit bool
	// LimitTick is a positive tick bound when enabled, otherwise zero.
	// Buy admits ticks <= this value, Sell admits ticks >= this value.
	LimitTick int64
	// UseBudget enables a nominal ceiling for Buy only.
	// It remains enabled when the supplied ceiling is zero.
	UseBudget bool
	// BudgetTickLots is the unsigned ceiling in tick-lots, before external fees.
	// It must be zero when UseBudget is false; the full uint64 range is admitted.
	BudgetTickLots uint64
}

// Part describes one positive modeled consumption at an original book rank.
// It preserves displayed participation capacity separately from selected lots.
//
// Implementation:
//   - Stage 1: determine independently rounded available capacity at the original rank.
//   - Stage 2: apply remaining quantity and optional affordability bounds.
//   - Stage 3: emit a scalar record only when the selected quantity is positive.
//
// Behavior highlights:
//   - 0 < TakenLots <= AvailableLots; original Rank is not compacted.
//
// Inputs:
//   - an admitted level and the request's explicit constraints.
//
// Returns:
//   - Parts and Part(i) expose value records, detached from the book.
//
// Errors:
//   - Part returns ErrNilResult or ErrIndex for an invalid access.
//
// Determinism:
//   - positive parts preserve strictly increasing original rank order.
//
// Complexity:
//   - O(1) per part, at most 32 bytes of payload on amd64.
//
// Notes:
//   - caller mutations can invalidate the witness; a zero Part is not a fill.
//
// AI-Hints:
//   - do not interpret Part as an exchange-confirmed Fill or reset its Rank.
type Part struct {
	// Rank is the zero-based original opposite-side index.
	// It can differ from the position in Parts when earlier ranks round to zero.
	Rank int
	// PriceTick is the positive execution coordinate in instrument ticks.
	// It equals the selected snapshot level's price, not an interpolated price.
	PriceTick int64
	// AvailableLots is the independently rounded participation capacity.
	// This value is recorded before request and optional budget truncation.
	AvailableLots uint64
	// TakenLots is the positive modeled consumption in integer lots.
	// It is at most AvailableLots and the remaining request at this rank.
	TakenLots uint64
}

// Result is a complete, possibly unfilled, static execution witness.
// It publishes exact quantities, nominal amount and rational price diagnostics.
//
// Implementation:
//   - Stage 1: count positive parts with the canonical walk and admit output size.
//   - Stage 2: repeat the same walk to materialize exact-length parts and scalar totals.
//   - Stage 3: verify scalar agreement and publish independent exact-number objects
//     after final context admission.
//
// Behavior highlights:
//   - Taken + Remaining = Requested; Notional = sum(PriceTick*TakenLots).
//   - No taken lots implies nil rationals, nil Parts, and non-nil zero Notional.
//
// Inputs:
//   - constructed by Compute from one immutable snapshot and one Request.
//
// Returns:
//   - caller-owned witness with no retained snapshot references.
//
// Errors:
//   - Compute returns nil on failure; Part distinguishes absent and invalid access.
//
// Determinism:
//   - original ranks, exact arithmetic, fixed stop priority.
//
// Complexity:
//   - O(k) payload in positive parts plus bounded exact-number storage.
//
// Notes:
//   - a shallow struct copy shares slice storage and all three number pointers.
//   - Separate calls are independent; concurrent mutation of one result is unsupported.
//
// Nilability:
//   - IsNil checks pointer identity only; Part rejects a nil receiver.
//   - A non-nil zero result is not a published witness and has no parts.
//
// AI-Hints:
//   - never treat a non-nil result as proof of Filled or actual execution.
//   - Do not add spread to CostFromBest or copy initialized big.Int/big.Rat by value.
type Result struct {
	// Requested is the original positive requested quantity in lots.
	// It equals the admitted Request.Lots without clamping.
	Requested uint64
	// Taken is the sum of positive part quantities, in lots.
	// It is at most Requested and zero for a witness with no parts.
	Taken uint64
	// Remaining equals Requested minus Taken, in lots.
	// It is zero exactly when Stop is Filled on a valid witness.
	Remaining uint64
	// Notional is the exact nonnegative sum of price times lots in tick-lots.
	// It is never nil on success and may require up to 127 significant bits.
	Notional *big.Int
	// VWAP is the exact quantity-weighted average price in ticks.
	// It is nil when Taken is zero, not a fabricated zero price.
	VWAP *big.Rat
	// CostFromBest is the nonnegative adverse average price difference in ticks.
	// Its baseline is original rank zero even if that rank supplies no lots.
	CostFromBest *big.Rat
	// Stop records the successful termination reason independently of errors.
	// A successful witness may represent incomplete modeled consumption.
	Stop Stop
	// Checked counts examined opposite-side ranks, including a rejecting rank.
	// It counts logical ranks once, not the aggregate work of both passes.
	Checked int
	// Parts contains only positive parts in original rank order.
	// Its length and capacity are exact; it is nil if no lots were taken.
	Parts []Part
}

// IsNil reports whether r is a nil result pointer, including through an interface.
// It does not establish readiness, successful completion or witness integrity.
//
// Implementation:
//   - Stage 1: compare the receiver with nil without dereferencing it.
//   - Stage 2: return the boolean without reading mutable fields.
//
// Behavior highlights:
//   - A non-nil zero Result and a successful zero-taken result both return false.
//
// Inputs:
//   - r: any *Result, including a typed nil pointer.
//
// Returns:
//   - bool: true exactly when r is nil.
//
// Errors:
//   - None; Part reports ErrNilResult separately when data access is requested.
//
// Determinism:
//   - Pointer identity only, independent of the book, request or Stop.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation or mutation.
//
// Notes:
//   - Satisfies the structural Nilable interface without importing graph/core.
//
// AI-Hints:
//   - Check Compute's error before using the witness; IsNil is not IsFilled.
//   - A caller-modified non-nil result is not certified by this method.
func (r *Result) IsNil() bool {
	// Pointer equality is safe even for a typed nil receiver.
	return r == nil
}
