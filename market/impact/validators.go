// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact admits scalar policy and complete confirmed execution ledgers.
// This file proves safe clocks, quantity arithmetic and witness presence before allocation.
package impact

import (
	"context"
	"math"
)

// validateHeader admits explicit scalar policy and reference before ledger inspection.
// It preserves the observable error order without reading any fill or allocating a result.
//
// Implementation:
//   - validate options, order, decision/reference, then presence and extent.
//
// Inputs:
//   - value policy/order and borrowed ledger; context was already admitted.
//
// Returns:
//   - nil only after all scalar and resource gates pass.
//
// Errors:
//   - ErrOptions, ErrOrder, ErrClock, ErrQuote, ErrNilInput, ErrLimit in order.
//
// Determinism:
//   - fixed admission order even for an empty ledger.
//
// Complexity:
//   - O(1) time and space.
//
// AI-Hints:
//   - a nil ledger is not a known zero-fill attempt; do not skip reference admission.
func validateHeader(order Order, fills []Fill, opts Options) error {
	// Validate the policy before any time arithmetic or source-field interpretation.
	if opts.HorizonNS <= 0 || opts.MaxAgeNS < 0 || opts.MaxAgeNS >= opts.HorizonNS || opts.CutNS < 0 {
		return ErrOptions
	}
	// A side must be explicit and its quantity must admit positive fill weights.
	if (order.Side != Buy && order.Side != Sell) || order.Lots == 0 {
		return ErrOrder
	}
	// The decision is an inclusive boundary, not a wall-clock default.
	if order.DecisionNS < 0 || order.DecisionNS > opts.CutNS {
		return ErrClock
	}
	// Reference must have been available by the decision, even if no fills occurred.
	if err := validateQuote(order.Reference, order.DecisionNS, opts.MaxAgeNS); err != nil {
		return err
	}
	// Distinguish omitted evidence from an explicitly empty ledger.
	if fills == nil {
		return ErrNilInput
	}
	// Bound the slice payload before allocating it; exact-number objects are additional.
	if len(fills) > MaxFills || len(fills) > math.MaxInt/rowBytes {
		return ErrLimit
	}
	return nil
}

// validateQuote checks both clocks before price geometry and establishes safe age subtraction.
// Short-circuit ordering proves 0 <= EventNS <= boundary before boundary-EventNS.
//
// Inputs:
//   - q is the provided witness; boundary and age are admitted nonnegative nanoseconds.
//
// Returns:
//   - nil for an admissible witness, not proof that it is the latest source record.
//
// Errors:
//   - ErrClock precedes ErrQuote; inclusive age equality is valid.
//
// Complexity:
//   - O(1) time and space.
//
// AI-Hints:
//   - never subtract a negative event time or measure age from AvailableNS.
func validateQuote(q Quote, boundary, age int64) error {
	// Evaluate the ordered clock chain before subtracting the event from its boundary.
	if q.EventNS < 0 || q.AvailableNS < q.EventNS || q.AvailableNS > boundary || boundary-q.EventNS > age {
		return ErrClock
	}
	// Reject nonpositive, locked and crossed quotes after temporal admission.
	if q.BidTick <= 0 || q.AskTick <= q.BidTick {
		return ErrQuote
	}
	return nil
}

// validateLedger checks every row before allocating output and proves safe kernel arithmetic.
// It keeps only the previous delivery key and residual lot budget; event time is not sorted.
//
// Implementation:
//   - poll, check each field in fixed precedence, update local admission state.
//
// Inputs:
//   - admitted header, borrowed ledger and active context.
//
// Returns:
//   - first indexed error or nil; never a partially accepted result.
//
// Errors:
//   - ErrSequence, ErrClock, ErrFill, ErrOverfill, ErrOverflow and mark-presence ErrQuote.
//   - Mark ErrClock and ErrQuote follow; cancellation is checked per block.
//
// Determinism:
//   - original input index, not event-time order.
//
// Complexity:
//   - O(n) time, O(1) auxiliary storage; no retained row array.
//
// AI-Hints:
//   - do not validate only matched rows or sort by event time to repair bad delivery order.
func validateLedger(ctx context.Context, order Order, fills []Fill, opts Options) error {
	// Track remaining requested lots rather than summing unsigned fills.
	remaining := order.Lots
	var sequence uint64
	var available int64
	for i, f := range fills {
		// Poll before each block of at most 128 rows.
		if i%contextBlock == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Sequence and delivery order take precedence over execution clocks.
		if f.Sequence <= sequence || (i > 0 && f.AvailableNS < available) {
			return rowError(i, ErrSequence)
		}
		// Confirmation may follow DueNS, but both clocks must fit the admitted cut.
		if f.EventNS < order.DecisionNS || f.AvailableNS < f.EventNS || f.AvailableNS > opts.CutNS {
			return rowError(i, ErrClock)
		}
		// Both economic fields must be positive before subtracting the weight.
		if f.PriceTick <= 0 || f.Lots == 0 {
			return rowError(i, ErrFill)
		}
		// Subtract from the admitted remainder instead of adding uint64 quantities.
		if f.Lots > remaining {
			return rowError(i, ErrOverfill)
		}
		remaining -= f.Lots
		// Check before adding positive horizon to a nonnegative event time.
		if f.EventNS > math.MaxInt64-opts.HorizonNS {
			return rowError(i, ErrOverflow)
		}
		due := f.EventNS + opts.HorizonNS
		// A missing witness must be structurally absent; a pending one cannot be present.
		if (!f.HasMark && f.Mark != (Quote{})) || (f.HasMark && due > opts.CutNS) {
			return rowError(i, ErrQuote)
		}
		// Present and mature witnesses must pass clock checks before quote geometry.
		if f.HasMark {
			if err := validateQuote(f.Mark, due, opts.MaxAgeNS); err != nil {
				return rowError(i, err)
			}
		}
		// Only the successfully validated row can become the next delivery anchor.
		sequence, available = f.Sequence, f.AvailableNS
	}
	return nil
}
