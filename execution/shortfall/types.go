// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall defines fixed-quantity execution evidence and owning results.
// This file fixes units, presence masks and the nil-state convention.
package shortfall

import (
	"math/big"

	"github.com/lvlath/go/market/impact"
)

const (
	// Method identifies the fixed-quantity attribution law.
	// Persist it with the caller's source and grid revisions.
	Method = "fixed-quantity-shortfall-v1"
	// contextBlock bounds work between cancellation polls in either pass.
	contextBlock = 128
	// doubleScale converts a tick or atom into its doubled integer representation.
	doubleScale = 2
	// buySign and sellSign map economic direction to adverse cost.
	buySign  = 1
	sellSign = -1
)

// Fill records one confirmed execution and its fee evidence at the cut.
// Event and availability clocks are distinct; fee evidence is independently masked.
// Implementation:
//   - Admit source order, clocks, positive price and quantity, cap and fee mask.
//
// Behavior highlights:
//   - Rebates are negative; unavailable fees must carry a zero payload.
//
// Inputs:
//   - Scalar fields on the same instrument, clock and atom grid as the order.
//
// Returns:
//   - A value-only record, with no borrowed pointers.
//
// Errors:
//   - Measure classifies malformed records with ErrSequence, ErrFill, ErrOverfill or ErrFee.
//
// Determinism:
//   - Delivery sequence, not event time, fixes traversal order.
//
// Complexity:
//   - O(1) storage per record.
//
// Notes:
//   - Deduplication and fee release time certification belong to the caller.
//
// AI-Hints:
//   - A modeled sweep part is not a confirmed fill.
type Fill struct {
	// Sequence is the positive source delivery key.
	// It strictly increases, with gaps allowed.
	Sequence uint64
	// EventNS is the execution timestamp in nanoseconds.
	// It belongs to the half-open decision-to-end interval.
	EventNS int64
	// AvailableNS is the confirmation timestamp in nanoseconds.
	// It is nondecreasing and no later than the cut.
	AvailableNS int64
	// PriceTick is the positive integer execution price.
	// It is not a currency value or rounded midpoint.
	PriceTick int64
	// Lots is the positive confirmed quantity.
	// Its cumulative sum cannot exceed the original order size.
	Lots uint64
	// FeeKnown reports whether the entire row fee is known at the cut.
	// A known zero is distinct from an unavailable charge.
	FeeKnown bool
	// FeeAtoms is the signed entire-row charge in settlement atoms.
	// Negative values are rebates; absent evidence requires zero payload.
	FeeAtoms int64
}

// Options fixes the horizon, information cut, grid and independent witnesses.
// No defaulting or implicit quote selection is performed.
// Implementation:
//   - Validate temporal and grid policy before source rows.
//
// Behavior highlights:
//   - Complete certifies executions, not their fees or the end mark.
//
// Inputs:
//   - Explicit clocks, positive atom scale and caller-certified presence flags.
//
// Returns:
//   - Value policy borrowed for one call.
//
// Errors:
//   - ErrOptions or ErrQuote for invalid policies or witnesses.
//
// Determinism:
//   - No wall clock, inferred horizon or fallback scale.
//
// Complexity:
//   - O(1) time and space for scalar admission.
//
// Notes:
//   - The zero value is invalid.
//
// AI-Hints:
//   - Do not set Complete from KnownLots alone.
type Options struct {
	// EndNS is the fixed exclusive execution endpoint.
	// A terminal quote must be available by this time.
	EndNS int64
	// CutNS is the inclusive knowledge boundary.
	// Late confirmations may be admitted without extending EndNS.
	CutNS int64
	// MaxAgeNS limits quote event age at each benchmark boundary.
	// It is nonnegative and strictly below the intention horizon length.
	MaxAgeNS int64
	// AtomsPerTickLot is the positive exact settlement scale.
	// One tick times one lot equals this many atoms.
	AtomsPerTickLot uint64
	// Complete certifies the full execution ledger through EndNS.
	// It cannot be true before EndNS and does not certify fees.
	Complete bool
	// HasEndQuote declares presence of a terminal quote.
	// Presence is forbidden before EndNS.
	HasEndQuote bool
	// EndQuote holds the terminal benchmark witness by value.
	// It must be zero when HasEndQuote is false.
	EndQuote impact.Quote
}

// Result separates known execution costs from independently identified residual cost.
// Every nonnil rational owns its mutable storage; nil is undefined, not zero.
// Implementation:
//   - Accumulate doubled atoms after full admission, then publish independent rationals.
//
// Behavior highlights:
//   - TotalAtoms is defined only with complete executions and all required components.
//
// Inputs:
//   - Construct through Measure; a zero-value Result is not a certified report.
//
// Returns:
//   - A detached aggregate, with no input retention.
//
// Errors:
//   - Measure publishes nil on every error.
//
// Determinism:
//   - Exact reduced fractions and explicit evidence masks.
//
// Complexity:
//   - O(1) retained space for bounded-width inputs.
//
// Notes:
//   - Concurrent read-only access is safe; concurrent mutation is unsupported.
//   - Shallow copies of Result share pointers; separate Measure calls do not.
//
// Nilability:
//   - IsNil checks pointer identity, not readiness.
//
// AI-Hints:
//   - Never subtract shortfall again from realized P&L or fit Q from VWAP.
type Result struct {
	// KnownLots counts all admitted confirmed lots.
	// It is not evidence of ledger completeness.
	KnownLots uint64
	// ResidualKnown reports independent execution completeness.
	// It remains false even when KnownLots equals Q in an incomplete ledger.
	ResidualKnown bool
	// ResidualLots is Q minus KnownLots only when ResidualKnown is true.
	// Otherwise the zero payload is unused.
	ResidualLots uint64
	// MissingFeeLots counts known lots with unavailable fees.
	// It is bounded by KnownLots, not by unconfirmed quantity.
	MissingFeeLots uint64
	// PriceAtoms is the signed price cost on known fills.
	// It is always nonnil on success, including an empty known population.
	PriceAtoms *big.Rat
	// FeeAtoms sums signed fees on known fills when every row fee is known.
	// It is nil if any known fill lacks a fee.
	FeeAtoms *big.Rat
	// OpportunityAtoms values the confirmed residual at the terminal midpoint.
	// A confirmed zero residual needs no mark; unknown residuals have nil cost.
	OpportunityAtoms *big.Rat
	// TotalAtoms sums the three components only when all evidence is sufficient.
	// Positive values are adverse comparative costs, not additional cash debits.
	TotalAtoms *big.Rat
	// Pending reports CutNS < EndNS.
	// It describes horizon maturity, independently of fee readiness.
	Pending bool
	// MissingMark reports a confirmed positive residual without an end quote.
	// An incomplete ledger cannot establish this condition.
	MissingMark bool
	// Incomplete reports the absence of independent execution completeness.
	// It may remain true after the horizon and even after Q is reached.
	Incomplete bool
}

// IsNil reports whether r is a nil pointer without inspecting its fields.
// A nonnil zero-value Result is not evidence of a successful measurement.
// Implementation:
//   - Compare pointer identity without dereferencing.
//
// Behavior highlights:
//   - Safe on a typed nil receiver.
//
// Inputs:
//   - r: any *Result.
//
// Returns:
//   - True only for nil.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pure pointer comparison.
//
// Complexity:
//   - O(1) time and space.
//
// Notes:
//   - No readiness or integrity check is performed.
//
// AI-Hints:
//   - Check the actual measurement error and masks independently.
func (r *Result) IsNil() bool { return r == nil }
