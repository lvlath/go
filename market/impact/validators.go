// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import (
	"context"
	"math"
)

// validateHeader admits scalar policy and reference before inspecting the ledger.
func validateHeader(order Order, fills []Fill, opts Options) error {
	if opts.HorizonNS <= 0 || opts.MaxAgeNS < 0 || opts.MaxAgeNS >= opts.HorizonNS || opts.CutNS < 0 {
		return ErrOptions
	}
	if (order.Side != Buy && order.Side != Sell) || order.Lots == 0 {
		return ErrOrder
	}
	if order.DecisionNS < 0 || order.DecisionNS > opts.CutNS {
		return ErrClock
	}
	if err := validateQuote(order.Reference, order.DecisionNS, opts.MaxAgeNS); err != nil {
		return err
	}
	if fills == nil {
		return ErrNilInput
	}
	// Bound the slice payload before allocating it; exact-number objects are additional.
	if len(fills) > MaxFills || len(fills) > math.MaxInt/rowBytes {
		return ErrLimit
	}
	return nil
}

// validateQuote checks clocks first, making subtraction safe before age evaluation.
func validateQuote(q Quote, boundary, age int64) error {
	if q.EventNS < 0 || q.AvailableNS < q.EventNS || q.AvailableNS > boundary || boundary-q.EventNS > age {
		return ErrClock
	}
	if q.BidTick <= 0 || q.AskTick <= q.BidTick {
		return ErrQuote
	}
	return nil
}

// validateLedger checks every row before allocating output; no input is modified.
func validateLedger(ctx context.Context, order Order, fills []Fill, opts Options) error {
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
		if f.EventNS < order.DecisionNS || f.AvailableNS < f.EventNS || f.AvailableNS > opts.CutNS {
			return rowError(i, ErrClock)
		}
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
		if f.HasMark {
			if err := validateQuote(f.Mark, due, opts.MaxAgeNS); err != nil {
				return rowError(i, err)
			}
		}
		sequence, available = f.Sequence, f.AvailableNS
	}
	return nil
}
