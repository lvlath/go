// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall exposes the canonical fixed-quantity attribution facade.
// This file admits the complete evidence set and delegates to one numerical kernel.
package shortfall

import (
	"context"

	"github.com/lvlath/go/market/impact"
)

// Measure attributes the adverse comparative cost of a fixed-quantity intention.
// It distinguishes known components from unknown residual, fees and terminal marking.
// Implementation:
//   - Stage 1: admit context, horizon/grid, resource extent, order and benchmarks.
//   - Stage 2: scan every fill in source order before wide arithmetic.
//   - Stage 3: fold doubled atoms, publish independent fractions and poll before return.
//
// Behavior highlights:
//   - Nil and empty slices both denote an empty known cohort; Complete is independent.
//   - EndNS is exclusive for executions and inclusive for terminal quote availability.
//   - A full known quantity does not establish a complete ledger.
//
// Inputs:
//   - ctx: usable nonnil context; typed-nil implementations are unsupported.
//   - order: fixed positive lot cap, side, decision and certified reference quote.
//   - fills: borrowed read-only delivery-ordered records, with fee evidence at CutNS.
//   - opts: explicit fixed horizon, age, cut, exact scale and independent evidence.
//
// Returns:
//   - *Result: detached report with independently owned nonnil rational fields.
//   - error: first observed failure; errors.Is preserves domain and context classes.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrOptions, ErrResource, ErrOrder, ErrQuote in header order.
//   - ErrSequence, ErrFill, ErrOverfill, ErrFee within each row, with its original index.
//   - ctx.Err() at phase boundaries and before each block of 128 rows in both passes.
//
// Determinism:
//   - Original delivery order, exact arithmetic, no implicit selection or sorting.
//
// Complexity:
//   - O(n) time and O(1) extra space for the fixed input widths, including output.
//
// Notes:
//   - Concurrent mutation of inputs is unsupported. Independent calls share no state.
//   - Completeness, fee availability, grid identity and source deduplication are external.
//
// AI-Hints:
//   - Never fit Q from realized VWAP, replace unknown components with zero, or debit
//     comparative shortfall again from realized P&L.
func Measure(ctx context.Context, order impact.Order, fills []Fill, opts Options) (*Result, error) {
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateHeader(order, fills, opts); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	counts, err := validateLedger(ctx, order, fills, opts)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return measureValidated(ctx, order, fills, opts, counts)
}
