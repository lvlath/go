// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof exposes explicit causal alignment policies.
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
//   - ErrNilContext: the context interface is nil, before any other inspection.
//   - context.Canceled, context.DeadlineExceeded: admission or subsequent polls;
//     a distinct caller cause is preserved for errors.Is.
//   - ErrOptions: negative age or nonpositive count limits, in field order.
//   - ErrBudget: observation count, then query count or output byte representation.
//   - ErrClock: negative event/decision time or availability before its event.
//   - ErrOrder: non-strict delivery key or decreasing decision time; clock checks
//     precede order within each row; all observations precede all queries.
//
// Determinism:
//   - Validate observations before queries, in original index order.
//   - The winner maximizes (EventNS, Revision, AvailableNS); equal decision times
//     return equal matches because the entire eligible batch precedes publication.
//
// Complexity:
//   - Time O(n+q), space O(1) beyond O(q) output, including validation and allocation.
//
// Notes:
//   - Borrow inputs only until return. Concurrent input mutation is unsupported.
//   - Typed-nil custom contexts are outside the supported context domain.
//   - Context cancellation preserves both the standard error and a distinct cause.
//   - Count limits bound admitted work; they do not guarantee physical memory.
//
// AI-Hints:
//   - Do not skip validation of a future suffix or filter invalid revisions.
//   - Use the returned index only with the original source and session identity.
func Join(ctx context.Context, observations []Observation, queries []Query, opts Options) (*JoinResult, error) {
	// Stage 1: Reject a missing context before inspecting options or input slices.
	if ctx == nil {
		return nil, ErrNilContext
	}
	// A completed context takes precedence over all policy and data errors.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Freeze the explicit freshness and count policy before examining input shape.
	if err := validateOptions(opts); err != nil {
		return nil, err
	}
	// Poll before the resource gate, preserving phase-specific cancellation.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Reject inadmissible work or output size before reading any elements.
	if err := validateBudget(len(observations), len(queries), opts); err != nil {
		return nil, err
	}
	// Do not start the potentially long observation admission on a canceled call.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Stage 2: Validate even observations unavailable at the last query.
	if err := validateObservations(ctx, observations); err != nil {
		return nil, err
	}
	// Observe cancellation before transitioning from observations to queries.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Query validation follows the complete observation admission phase.
	if err := validateQueries(ctx, queries); err != nil {
		return nil, err
	}
	// Do not allocate a result if cancellation is already observable.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Stage 3: Only now may the kernel allocate and publish detached matches.
	return joinValidated(ctx, observations, queries, opts.MaxAgeNS)
}

// JoinAt aligns one decision with the original available evidence of a session.
// It preserves the complete JoinResult, including the consumed delivery count.
//
// Implementation:
//   - Stage 1: Represent decisionNS as one Query without sorting or copying observations.
//   - Stage 2: Delegate all admission, selection, and classification to Join.
//   - Stage 3: Return the canonical result and error without reinterpretation.
//
// Behavior highlights:
//   - A successful call has exactly one match, including when evidence is Missing.
//   - All observations, including the future suffix, are validated.
//
// Inputs:
//   - ctx: active non-nil context with the same cancellation law as Join.
//   - observations: read-only delivery-ordered observations of one source/session.
//   - decisionNS: inclusive nonnegative availability cutoff in nanoseconds.
//   - opts: explicit age and positive observation/query budgets; no defaults.
//
// Returns:
//   - *JoinResult: detached single-query result, with Consumed; nil on failure.
//   - error: the unchanged canonical error or nil.
//
// Errors:
//   - Identical categories, diagnostics, and precedence to Join with one Query.
//
// Determinism:
//   - Same original indices, winner key, and complete delivery batch as Join.
//
// Complexity:
//   - Time O(n), auxiliary and result space O(1).
//
// Notes:
//   - Suitable for auditing one cutoff, not repeated point-by-point batch replay.
//   - Inputs are borrowed only during the call; result ownership follows Join.
//
// AI-Hints:
//   - Do not loop over JoinAt for many chronological decisions; use Join once.
//   - Do not interpret an existing Missing cell as an error or a ready payload.
func JoinAt(ctx context.Context, observations []Observation, decisionNS int64, opts Options) (*JoinResult, error) {
	// Use a single query while preserving every canonical admission rule.
	return Join(ctx, observations, []Query{{DecisionNS: decisionNS}}, opts)
}

// JoinExact admits only valid winning observations whose event age is zero.
// It fixes MaxAgeNS to zero without bypassing delivery or revision precedence.
//
// Implementation:
//   - Stage 1: Assemble the zero-age policy with caller-supplied count limits.
//   - Stage 2: Delegate all checks and causal alignment to Join.
//   - Stage 3: Return the unmodified canonical result and error.
//
// Behavior highlights:
//   - Ready implies EventNS == AvailableNS == DecisionNS.
//   - Older invalid winners remain Invalid, not Stale or Missing.
//
// Inputs:
//   - ctx: active non-nil context with the same cancellation law as Join.
//   - observations: read-only strictly delivery-ordered observations.
//   - queries: read-only nondecreasing decision nanoseconds.
//   - maxObservations, maxQueries: positive inclusive count limits.
//
// Returns:
//   - *JoinResult: detached matches and consumed prefix, nil on failure.
//   - error: the unchanged canonical error or nil.
//
// Errors:
//   - Same admission categories and order as Join with MaxAgeNS == 0.
//
// Determinism:
//   - Identical to Join under the explicitly selected zero-age policy.
//
// Complexity:
//   - Time O(n+q), space O(1) beyond O(q) detached output.
//
// Notes:
//   - This is not an exact-event lookup ignoring availability or a zero-latency guarantee.
//   - No inferred limits, timestamp conversion, or input mutation is performed.
//
// AI-Hints:
//   - Choose Join with an explicit nonzero MaxAgeNS for tolerated event age.
//   - Do not filter delayed observations: they still affect Consumed and classification.
func JoinExact(ctx context.Context, observations []Observation, queries []Query, maxObservations, maxQueries int) (*JoinResult, error) {
	// Keep resource admission explicit while selecting the strict freshness policy.
	return Join(ctx, observations, queries, Options{
		MaxAgeNS:        0,
		MaxObservations: maxObservations,
		MaxQueries:      maxQueries,
	})
}
