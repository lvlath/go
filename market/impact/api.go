// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact exposes filled execution attribution and detached row access.
// This file owns admission and explicit policy facades, never a second numerical kernel.
package impact

import "context"

// Measure measures one order's confirmed executions at one explicit horizon.
// It separates filled-only price cost from jointly observable horizon attribution.
//
// Implementation:
//   - Stage 1: admit the context, options, order, reference and ledger extent in that order.
//   - Stage 2: validate every fill in delivery order without allocating the result rows.
//   - Stage 3: accumulate signed double-tick integers and publish independent reduced rationals.
//
// Behavior highlights:
//   - A non-nil empty ledger is valid; a nil ledger is omitted input.
//   - CostAll weights every confirmed lot; the other three means weight only MatchedLots.
//   - Pending and Missing retain Cost, not Move or Markout; defined zeros remain non-nil.
//   - Poll cancellation at phase boundaries and before blocks of at most 128 rows.
//
// Inputs:
//   - ctx: non-nil usable context; typed-nil implementations are unsupported.
//   - order: positive intended lots and a decision-time quote on a common tick/lot grid.
//   - fills: read-only confirmed ledger in increasing Sequence and nondecreasing AvailableNS.
//   - opts: explicit horizon, maximum quote event age and inclusive knowledge cut in nanoseconds.
//
// Returns:
//   - *Result: detached rows and independent exact rationals; nil on every error.
//   - error: first observed admission or cancellation failure, preserving errors.Is.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrOptions, ErrOrder, ErrClock, ErrQuote,
//     ErrNilInput and ErrLimit during scalar and extent admission, in that order.
//   - ErrSequence, ErrClock, ErrFill, ErrOverfill, ErrOverflow, ErrQuote (mark presence),
//     ErrClock (mark time), ErrQuote (mark prices) within each row, with original index.
//   - ctx.Err() at a subsequent polling boundary; no partial result is published.
//
// Determinism:
//   - Both passes preserve original indices; no sorting, rounding or hidden quote selection.
//
// Complexity:
//   - Time O(n), retained space O(n), bounded wide-arithmetic scratch O(1).
//
// Notes:
//   - Inputs are borrowed only until return; concurrent mutation is unsupported.
//   - The caller certifies source identity, revisions, units, quote selection and fill uniqueness.
//   - A late confirmation does not extend the deadline for its mark quote.
//
// AI-Hints:
//   - Never substitute CostAll for CostMatched in the matched attribution identity.
//   - Never double an int64 price or uint64 lot sum before widening.
//   - Do not turn a malformed supplied mark into Missing or a simulated Part into a Fill.
func Measure(ctx context.Context, order Order, fills []Fill, opts Options) (*Result, error) {
	// Admit context first so missing or completed contexts outrank malformed inputs.
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Reject invalid policies, reference and resource extent before scanning the ledger.
	if err := validateHeader(order, fills, opts); err != nil {
		return nil, err
	}
	// Observe cancellation at the transition to complete row admission.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Even an unobservable tail must be valid; no result array exists during this pass.
	if err := validateLedger(ctx, order, fills, opts); err != nil {
		return nil, err
	}
	// Do not allocate retained rows if cancellation is already observable.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The sole kernel receives only validated values and owns final publication.
	return measureValidated(ctx, order, fills, opts)
}

// MeasureAt evaluates a caller-prepared ledger at an explicitly substituted knowledge cut.
// It preserves the horizon and age policy while leaving snapshot selection to the caller.
//
// Implementation:
//   - Stage 1: replace CutNS in the local Options value.
//   - Stage 2: delegate all admission, accumulation and publication to Measure.
//
// Behavior highlights:
//   - No fill or mark is filtered, cleared or selected automatically.
//   - Pending may mature at a later cut; a mark must still have been available by DueNS.
//
// Inputs:
//   - ctx, order, fills, opts: same as Measure; fills must already match the requested cut.
//   - cutNS: replacement nonnegative inclusive knowledge boundary, in nanoseconds.
//
// Returns:
//   - *Result, error: the canonical report and error without reinterpretation.
//
// Errors:
//   - Identical to Measure with the replacement CutNS; future confirmations fail with ErrClock.
//   - A supplied mark on a newly pending row fails with ErrQuote.
//
// Determinism:
//   - Exactly the same order and arithmetic as Measure with the replaced option.
//
// Complexity:
//   - Time O(n), retained space O(n), O(1) additional wrapper work.
//
// Notes:
//   - Options is copied by value; the original cut and borrowed input remain unchanged.
//
// AI-Hints:
//   - Rebuild the admitted ledger for each cut; this is not a historical replay or quote join.
func MeasureAt(ctx context.Context, order Order, fills []Fill, opts Options, cutNS int64) (*Result, error) {
	// Change only the explicit report boundary, not any observation or original option.
	opts.CutNS = cutNS
	return Measure(ctx, order, fills, opts)
}

// MeasureExact measures attribution using only quotes observed and known at each boundary.
// It fixes MaxAgeNS to zero for sources with a certified exact-time observation policy.
//
// Implementation:
//   - Stage 1: assemble explicit horizon and cut with zero age.
//   - Stage 2: delegate to Measure, preserving its full validation and exact arithmetic.
//
// Behavior highlights:
//   - Reference and every present Mark must have EventNS == AvailableNS == boundary.
//   - Absent horizon observations remain Pending or Missing as appropriate.
//
// Inputs:
//   - ctx, order, fills: same ownership and domains as Measure.
//   - horizonNS: strictly positive duration; cutNS: nonnegative inclusive knowledge cut.
//
// Returns:
//   - *Result, error: canonical report or nil with the original error.
//
// Errors:
//   - Identical to Measure with MaxAgeNS == 0, including ErrClock for non-exact quotes.
//
// Determinism:
//   - Identical to the canonical call under the explicit zero-age policy.
//
// Complexity:
//   - Time O(n), retained space O(n), O(1) additional wrapper work.
//
// Notes:
//   - Equal timestamps still need caller-certified ordering; this is not a zero-latency promise.
//
// AI-Hints:
//   - Do not round event times or replace stale quotes to satisfy the exact policy.
func MeasureExact(ctx context.Context, order Order, fills []Fill, horizonNS, cutNS int64) (*Result, error) {
	// Assemble a value policy without defaults or a second numerical path.
	return Measure(ctx, order, fills, Options{HorizonNS: horizonNS, MaxAgeNS: 0, CutNS: cutNS})
}

// At returns an independently owned copy of a row at its original ledger index.
// It preserves scalar metadata and nil values while cloning every defined rational.
//
// Implementation:
//   - Stage 1: reject a nil receiver, then an out-of-range index.
//   - Stage 2: copy the scalar record and clone each optional exact number separately.
//   - Stage 3: return the detached row without modifying the receiver.
//
// Behavior highlights:
//   - A defined zero is cloned; absent Move and Markout stay nil.
//   - Repeated accesses never share rational storage with each other or the report.
//
// Inputs:
//   - r: optional result pointer; i: zero-based index into its current Rows slice.
//
// Returns:
//   - Row: detached current evidence, or Row{} on failure.
//   - error: nil on success, otherwise a sentinel.
//
// Errors:
//   - ErrNilResult before ErrIndex; a non-nil empty result has no valid index.
//
// Determinism:
//   - Reads exactly the requested current row; no rescanning or recomputation.
//
// Complexity:
//   - Time and space O(1) for original published bounded-width rationals; otherwise
//     proportional to the total word lengths of caller-modified numbers being copied.
//
// Notes:
//   - Concurrent reads are safe only without concurrent writes to the receiver or its numbers.
//   - At is not a validator of caller-mutated public result fields.
//
// AI-Hints:
//   - Copying a populated big.Rat value or its pointer does not isolate its integer words.
func (r *Result) At(i int) (Row, error) {
	// Classify an absent receiver before reading the slice header.
	if r == nil {
		return Row{}, ErrNilResult
	}
	// Reject both negative and upper-bound indices before indexing.
	if i < 0 || i >= len(r.Rows) {
		return Row{}, ErrIndex
	}
	// Copy the scalar metadata, then detach all three optional rational pointers.
	row := r.Rows[i]
	row.Cost = cloneRat(row.Cost)
	row.Move = cloneRat(row.Move)
	row.Markout = cloneRat(row.Markout)
	return row, nil
}
