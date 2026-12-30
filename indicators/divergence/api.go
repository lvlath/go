// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence exposes causal confirmed-extrema matching and narrow result projections.
// This file owns admission and publication; all mathematical decisions stay in the kernel.
package divergence

import "context"

// Match selects the latest available left-hand feature of the same pivot kind.
// It publishes detached geometric witnesses, never retrospective trading decisions.
//
// Implementation:
//   - Stage 1: validate context, policy, resource budget, price and feature streams in that order.
//   - Stage 2: advance monotonic cursors, retire selected features and compare adjacent successful pairs.
//   - Stage 3: check cancellation before publishing the complete result.
//
// Behavior highlights:
//   - Equal availability admits the entire index-eligible feature prefix before each price.
//   - Missing matches break only their own kind's chain; excessive span starts a new anchor.
//   - Both finite amplitude differences are checked before any strict threshold comparison.
//
// Inputs:
//   - ctx: non-nil cancellation context; must satisfy the context.Context contract.
//   - price, feature: borrowed read-only points on one continuous original row grid, including empty inputs.
//   - options: explicit finite thresholds, nonnegative lag and positive span and combined count budget.
//
// Returns:
//   - *MatchResult: detached non-nil ledgers on success, including empty ledgers; nil on every error.
//
// Errors:
//   - ErrNilContext: nil context; ctx.Err(): cancellation or deadline expiry.
//   - ErrOptions: invalid policy; ErrBudget: input count or output payload admission failure.
//   - ErrEvent: invalid point; ErrOrder: valid point violates stream order (price before feature).
//   - ErrRange: a required amplitude difference is not finite; the error identifies the second price row.
//
// Determinism:
//   - Ascending price index, latest eligible feature index, strict binary64 comparisons.
//   - Valid later suffixes strictly beyond the delivery cutoff cannot change earlier successful ledgers.
//     Both calls must succeed under the same options; equal-delivery groups must be complete.
//
// Complexity:
//   - Time O(p+f), including both validation scans; result capacity O(min(p,f)), auxiliary space O(1).
//
// Notes:
//   - Independent calls share no mutable state. Concurrent input mutation is unsupported.
//   - Cancellation is checked at stage boundaries and every 256 cursor steps; no partial result escapes.
//   - MaxPoints limits combined input count, not physical RAM; the ledgers reserve up to min(p,f)
//     entries each even when there are no matches.
//
// AI-Hints:
//   - Never use Index or mathematical confirmation as a substitute for AvailableAt.
//   - Split real gaps into separate calls without compressing original coordinates.
func Match(ctx context.Context, price, feature []Point, options Options) (*MatchResult, error) {
	// Reject the entire call before allocating any result storage.
	if err := validate(ctx, price, feature, options); err != nil {
		return nil, err
	}
	// The canonical kernel owns pairing, comparison and final cancellation.
	return match(ctx, price, feature, options)
}

// MatchEvents returns only the geometric witnesses produced by Match.
// It reduces ledger projection boilerplate without changing matching or numerical policy.
//
// Implementation:
//   - Stage 1: invoke Match with the unchanged explicit options and inputs.
//   - Stage 2: transfer the owned Events slice, discarding pair and unmatched diagnostics.
//
// Behavior highlights:
//   - Empty success returns a non-nil empty slice; any failure returns nil and its original error.
//
// Inputs:
//   - ctx, price, feature, options: identical units, domains and ownership rules to Match.
//
// Returns:
//   - []Event: caller-owned detached witnesses in canonical order; nil on failure.
//
// Errors:
//   - Exactly Match's errors and precedence; errors.Is identities are preserved.
//
// Determinism:
//   - Identical to Match(...).Events for the same successful call.
//
// Complexity:
//   - Time O(p+f), peak result capacity O(min(p,f)), auxiliary space O(1); no second copy.
//
// Notes:
//   - This convenience operation still builds the canonical pair ledger internally.
//   - Use Match when coverage, misses or non-signaling pairs are relevant.
//
// AI-Hints:
//   - An empty event ledger does not establish that the feature matched every price.
func MatchEvents(ctx context.Context, price, feature []Point, options Options) ([]Event, error) {
	result, err := Match(ctx, price, feature, options)
	if err != nil {
		return nil, err
	}
	return result.Events, nil
}

// MatchLatestEvent projects the last historical witness in the canonical event ledger.
// It distinguishes absence of any witness from failure without implying a fresh signal at the cutoff.
//
// Implementation:
//   - Stage 1: execute Match with unchanged inputs and options.
//   - Stage 2: use MatchResult.LatestEvent to retrieve the final witness, including absence.
//
// Behavior highlights:
//   - A later unmatched or non-signaling price does not erase an already published witness.
//   - The returned event can therefore be older than the last price.
//
// Inputs:
//   - ctx, price, feature, options: same contract as Match.
//
// Returns:
//   - Event, true, nil for an existing witness; Event{}, false, nil for absence.
//   - Event{}, false, err on every failure.
//
// Errors:
//   - Exactly Match's sentinel and context errors, with unchanged precedence.
//
// Determinism:
//   - Last event in canonical second-price order, including ties in availability.
//
// Complexity:
//   - Time O(p+f), peak result capacity O(min(p,f)), auxiliary space O(1); projection O(1).
//
// Notes:
//   - This is a batch projection, not a streaming detector or a reduced-memory kernel.
//   - If a MatchResult already exists, use its LatestEvent method instead of rerunning Match.
//
// AI-Hints:
//   - Check ok and KnownAt against the caller's publication watermark and freshness policy.
//   - Never interpret an old witness as a new signal merely because the call just completed.
//   - For publication of an equal-availability group use Match or MatchEvents, not this
//     last-only projection: several events can share a publication coordinate.
func MatchLatestEvent(ctx context.Context, price, feature []Point, options Options) (Event, bool, error) {
	result, err := Match(ctx, price, feature, options)
	if err != nil {
		return Event{}, false, err
	}
	event, ok := result.LatestEvent()
	return event, ok, nil
}
