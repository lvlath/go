// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File api.go defines the canonical CVD facade and explicit policy shortcuts.
// All entry points preserve one numerical kernel and one validation order.

package cvd

import "context"

// Compute calculates exact signed volume prefixes within explicit reset segments.
// It preserves classification provenance and tracks unclassified quantity separately.
// Implementation:
//   - Stage 1: validate context, options, shape, initial anchor and output size.
//   - Stage 2: allocate detached channels and scan each record in input order.
//   - Stage 3: check context immediately before publishing the complete result.
//
// Behavior highlights:
//   - Sell(2^63) is representable; Buy(2^63) is not.
//   - Every delta and prefix must fit its output type before publication.
//   - Valid is independent of Complete; reset applies before the current record.
//
// Inputs:
//   - ctx: non-nil context, checked at entry, every 1024 records and publication.
//   - trades: classified records with a common quantity unit, read only, in caller-defined chronological order.
//   - reset: same length as trades; first flag true for nonempty input.
//   - opts: explicit Method and UnknownPolicy; the zero Options value is invalid.
//
// Returns:
//   - *Result: caller-owned channels, including non-nil empty slices on empty input.
//   - error: nil on success; otherwise the result is nil, never partial.
//
// Errors:
//   - ErrNilContext or ctx.Err(): context admission and cancellation checkpoints.
//   - ErrInvalidOption: unsupported Method or UnknownPolicy, before input access.
//   - ErrShape, ErrAnchor: incompatible lengths or missing initial reset.
//   - ErrSide: unsupported or policy-rejected side at the first failing record.
//   - ErrOverflow: unrepresentable output payload, signed delta, signed prefix or unknown prefix.
//
// Determinism:
//   - Argument precedence is context, options, shape, anchor, size; records are scanned
//     in ascending index order, with the first failing record winning absent cancellation.
//
// Complexity:
//   - Time O(n), output Space O(n), auxiliary Space O(1), including allocation and publication.
//
// Notes:
//   - Concurrent calls may read the same immutable inputs; concurrent input mutation is unsupported.
//   - The package does not retain inputs, infer trade signs, or verify ingestion coverage.
//   - Physical memory exhaustion is not a recoverable input error.
//
// AI-Hints:
//   - Do not insert synthetic resets, choose a method from price movement, or accept later compensation for overflow.
//   - Check error before consuming Result, and check Complete separately from Valid.
func Compute(ctx context.Context, trades []Trade, reset []bool, opts Options) (*Result, error) {
	if err := validate(ctx, trades, reset, opts); err != nil { // Admit structure before allocation.
		return nil, err
	}
	return accumulate(ctx, trades, reset, opts) // Sole kernel owns arithmetic and final cancellation.
}

// ComputeStrict calculates CVD only for records whose sides are all classified.
// It is Compute with RejectUnknown and an explicitly supplied classification method.
// Implementation:
//   - Stage 1: construct Options with the caller's Method and RejectUnknown.
//   - Stage 2: delegate validation and all numerical work to Compute.
//   - Stage 3: return its complete artifact and error unchanged.
//
// Behavior highlights:
//   - Even Unknown with zero volume is rejected; every successful Complete flag is true.
//
// Inputs:
//   - ctx: non-nil active context.
//   - trades: ordered read-only Buy/Sell records in one quantity unit.
//   - reset: aligned explicit reset flags with an initial anchor for nonempty input.
//   - method: one supported classification provenance; no default is inferred.
//
// Returns:
//   - *Result: all five detached channels and Method, or nil on error.
//
// Errors:
//   - Same categories and precedence as Compute with RejectUnknown, including ErrSide for any Unknown.
//
// Determinism:
//   - Identical validation and index order to the canonical call.
//
// Complexity:
//   - Time O(n), output Space O(n), auxiliary Space O(1).
//
// Notes:
//   - Does not remove diagnostics, verify classifier accuracy, or certify feed coverage.
//
// AI-Hints:
//   - Use this for strict admission, not to silently drop records with unknown sides.
func ComputeStrict(ctx context.Context, trades []Trade, reset []bool, method Method) (*Result, error) {
	return Compute(ctx, trades, reset, Options{Method: method, UnknownPolicy: RejectUnknown})
}

// ComputeTracked calculates CVD while retaining every unclassified quantity.
// It is Compute with TrackUnknown and an explicitly supplied classification method.
// Implementation:
//   - Stage 1: construct Options with the caller's Method and TrackUnknown.
//   - Stage 2: delegate validation and all numerical work to Compute.
//   - Stage 3: return its complete artifact and error unchanged.
//
// Behavior highlights:
//   - Unknown records contribute zero signed delta but retain their full unsigned quantity.
//   - Positive unknown volume makes Complete false until the next reset; Valid stays true on success.
//
// Inputs:
//   - ctx: non-nil active context.
//   - trades: ordered read-only classified or Unknown records in one quantity unit.
//   - reset: aligned explicit reset flags with an initial anchor for nonempty input.
//   - method: one supported classification provenance; no default is inferred.
//
// Returns:
//   - *Result: all five detached channels and Method, or nil on error.
//
// Errors:
//   - Same categories and precedence as Compute with TrackUnknown, including unsigned prefix overflow.
//
// Determinism:
//   - Identical validation and index order to the canonical call.
//
// Complexity:
//   - Time O(n), output Space O(n), auxiliary Space O(1).
//
// Notes:
//   - An invalid Side code remains an error, not an Unknown record.
//
// AI-Hints:
//   - Do not publish a tracked partial classification as fully classified order flow.
func ComputeTracked(ctx context.Context, trades []Trade, reset []bool, method Method) (*Result, error) {
	return Compute(ctx, trades, reset, Options{Method: method, UnknownPolicy: TrackUnknown})
}
