// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This file exposes the validated public facade; the scan stays private.
package asof

import "context"

// Join aligns decisions with the maximum available bitemporal evidence.
// It separates event time from delivery time and preserves original indices.
// Implementation:
//   - Stage 1: Validate context, options and resource budgets.
//   - Stage 2: Validate all observations, then all queries, in input order.
//   - Stage 3: Scan the eligible prefix and publish detached matches atomically.
//
// Behavior highlights:
//   - Equal delivery batches are consumed entirely before a decision is emitted.
//   - Invalid winners mask prior versions; age equality is Ready when valid.
//
// Inputs:
//   - ctx: non-nil context interface with a usable implementation.
//   - observations: read-only, strict (AvailableNS, EventNS, Revision) order.
//   - queries: read-only, nondecreasing nonnegative decision nanoseconds.
//   - opts: explicit nonnegative age and positive count limits.
//
// Returns:
//   - *JoinResult: detached, non-nil Matches on success, even for zero queries.
//   - error: nil on success; all failures return nil result.
//
// Errors:
//   - ErrNilContext, context error, ErrOptions, ErrBudget, then per-row ErrClock
//     or ErrOrder for observations before queries, subject to cancellation polling.
//
// Determinism: winner maximizes (EventNS, Revision, AvailableNS).
// Complexity: Time O(n+q), Space O(1) beyond O(q) output.
// Notes: Inputs must not be mutated during Join; results share no input storage.
// Typed-nil custom contexts are outside the supported context domain.
// Context cancellation preserves both the standard error and a distinct cause.
// AI-Hints:
//   - Do not skip validation of a future suffix or filter invalid revisions.
//   - Use the returned index only with the original source and session identity.
func Join(ctx context.Context, observations []Observation, queries []Query, opts Options) (*JoinResult, error) {
	// Admission precedes all reads and output allocation.
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if err := validateOptions(opts); err != nil {
		return nil, err
	}
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if err := validateBudget(len(observations), len(queries), opts); err != nil {
		return nil, err
	}
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if err := validateObservations(ctx, observations); err != nil {
		return nil, err
	}
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if err := validateQueries(ctx, queries); err != nil {
		return nil, err
	}
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	return joinValidated(ctx, observations, queries, opts.MaxAgeNS)
}
