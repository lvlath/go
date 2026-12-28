// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled execution attribution.
package impact

import "context"

// Measure measures one admitted order and its confirmed executions.
// It publishes exact per-lot differences and separate filled/matched averages.
//
// Implementation:
//   - Stage 1: admit context, options, order, reference and ledger extent.
//   - Stage 2: validate every fill in original order without allocating rows.
//   - Stage 3: compute wide integer sums and publish detached rational results.
//
// Behavior highlights:
//   - Empty nonnil input succeeds; omitted input fails. No rounding occurs.
//   - Cancellation is observed at phase boundaries and blocks of at most 128 rows.
//
// Inputs:
//   - ctx: nonnil usable context; typed-nil implementations are unsupported.
//   - order: one intended quantity and decision quote on a common grid.
//   - fills: read-only confirmed ledger, borrowed until return.
//   - opts: explicit horizon, maximum age and knowledge cut in nanoseconds.
//
// Returns:
//   - Independently owned result on success; nil on every error.
//
// Errors:
//   - ErrNilContext, context cancellation, ErrOptions, ErrOrder, ErrClock,
//     ErrQuote, ErrNilInput, ErrLimit during admission.
//   - ErrSequence, ErrClock, ErrFill, ErrOverfill, ErrOverflow, ErrQuote
//     during indexed validation, in the documented precedence order.
//
// Determinism:
//   - Input index order in both passes; no sorting or approximate arithmetic.
//
// Complexity:
//   - Time O(n), retained space O(n), bounded wide arithmetic scratch O(1).
//
// Notes:
//   - Concurrent mutation of the input is unsupported. No input is retained.
//   - Source identity, quote selection and causal inference are external.
//
// AI-Hints:
//   - Never substitute CostAll into the matched attribution identity.
//   - Never double an int64 price before converting to big.Int.
func Measure(ctx context.Context, order Order, fills []Fill, opts Options) (*Result, error) {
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
	if err := validateLedger(ctx, order, fills, opts); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return measureValidated(ctx, order, fills, opts)
}

// At returns a detached copy of a row at its original index.
// All nonnil rational numbers are newly allocated, including defined zeros.
//
// Implementation: check receiver and index, then copy each rational independently.
// Inputs: i is a zero-based row index.
// Returns: owning Row or zero Row on error.
// Errors: ErrNilResult precedes ErrIndex.
// Determinism: original input order, no recomputation.
// Complexity: O(1) time and space for an unmodified published row.
// Notes: caller-mutated arbitrarily large rationals cost proportional to their size.
// Concurrent mutation is unsupported; a zero-value receiver has no valid index.
// AI-Hints: copying a big.Rat value or pointer alone does not isolate its words.
func (r *Result) At(i int) (Row, error) {
	if r == nil {
		return Row{}, ErrNilResult
	}
	if i < 0 || i >= len(r.Rows) {
		return Row{}, ErrIndex
	}
	row := r.Rows[i]
	row.Cost = cloneRat(row.Cost)
	row.Move = cloneRat(row.Move)
	row.Markout = cloneRat(row.Markout)
	return row, nil
}
