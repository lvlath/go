// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor defines the canonical public boundary for realized trade reports.
// This file admits context, delegates all arithmetic, and publishes only complete reports.
package profitfactor

import "context"

// Compute calculates the profit factor of completed trading cycles in one pass.
// It preserves exact monetary totals and returns a correctly rounded ratio only
// when at least one trade is a loss.
//
// What / Why:
//   - Audit realized net PnL without fixed-width sum overflow or premature rounding.
//
// Implementation:
//   - Stage 1: admit a non-nil, non-canceled context.
//   - Stage 2: scan trades in input order, classify signs and accumulate big.Int sums.
//   - Stage 3: classify empty or zero-loss batches, otherwise round the exact big.Rat.
//   - Stage 4: recheck context immediately before publishing the detached Result.
//
// Behavior highlights:
//   - Nil and empty slices produce ReasonNoTrades; nonempty loss-free input produces
//     ReasonNoLosses. Both are successful undefined results with Value=+0.
//   - Loss-only batches produce a defined +0. Every int64, including MinInt64, is valid.
//   - No options are required: the closed-cycle definition, sign classification,
//     exact sums and undefined states are fixed for every caller.
//   - Context is checked before scanning, at index 0 and every 1024 elements,
//     and immediately before publication, including the empty and undefined paths.
//
// Inputs:
//   - ctx: required usable context; a nil interface is rejected. Typed-nil or broken
//     custom implementations are outside the contract.
//   - netPnLUnits: one net realized PnL per completed cycle, in a common currency
//     and fixed monetary unit. Caller owns the slice and must not mutate it concurrently.
//
// Returns:
//   - *Result: caller-owned report with canonical decimal sums and exact counts.
//   - error: nil on successful defined or undefined results; every error returns nil Result.
//
// Errors:
//   - ErrNilContext: nil context interface, before processing the input.
//   - ctx.Err(): cancellation or deadline failure observed during admission, scan or publication.
//   - ErrOverflow: defensive exact ratio range failure above MaxFloat64; mathematically
//     unreachable for an addressable int64 slice. No other input validation errors exist.
//
// Determinism:
//   - Scan order is increasing index; exact sums make all output fields permutation-invariant.
//   - After admission, the first observed failure wins; cancellation racing publication
//     after the final check may not be observed.
//
// Complexity:
//   - Time O(n), auxiliary space O(1) on fixed Go architectures, including output
//     formatting and rational finalization. Sums require O(64+log n) bits in the general model.
//
// Notes:
//   - No sorting, input copying, retained state, fees, currency conversion or position grouping.
//   - To compare mandates or periods, call Compute on each externally admitted slice;
//     for a pooled report, supply all comparable completed cycles, not their rounded PFs.
//   - Independent calls may run concurrently on read-only input.
//
// AI-Hints:
//   - Do not negate a signed int64 to obtain its magnitude; MinInt64 would overflow.
//   - Never convert the two monetary sums to float64 before dividing.
//   - Check err, then Valid and Reason; no-loss and no-trade reports are not measured zero.
func Compute(ctx context.Context, netPnLUnits []int64) (*Result, error) {
	// Admit the context before inspecting even an empty slice.
	if err := validateContext(ctx); err != nil {
		return nil, err
	}
	// All int64 values are admissible; delegate directly without a second scan.
	result, err := compute(ctx, netPnLUnits)
	if err != nil {
		return nil, err // Never expose an incomplete candidate.
	}
	// Gate every successful state, including an empty or loss-free report.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil // The candidate is detached and now belongs to the caller.
}
