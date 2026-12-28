// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage exposes the canonical causal episode-labeling boundary.
// This file owns admission, snapshot convenience and atomic publication, not event mathematics.
package firstpassage

import "context"

// Evaluate determines the first proven competing event on one sampled episode.
// It separates the decisive grid coordinate from the earliest availability of all required evidence.
// Implementation:
//   - Stage 1: Reject a nil context, existing cancellation and malformed Window; prepare the
//     exact grid and validate every supplied row in original order, including any suffix.
//   - Stage 2: Scan the uninterrupted observed prefix, distinguishing missing rows, explicit
//     loss, simultaneous events and exclusive events; examine End before declaring Timeout.
//   - Stage 3: Recheck cancellation immediately before publishing the detached value result.
//
// Behavior highlights:
//   - Exactly six successful outcomes; only TargetFirst, StopFirst and Timeout define a label.
//   - KnownAt is a prefix maximum, including the decisive witness when present, not the final
//     supplied row's availability. Pending carries the prefix maximum, not its diagnosis time.
//   - No allocation proportional to theoretical calendar length or number of supplied rows.
//
// Inputs:
//   - ctx: usable non-nil context; typed-nil implementations with unusable methods are unsupported.
//   - observations: read-only snapshot; rows must be strictly ascending by At, on (Origin, End],
//     with At<=KnownAt<=AsOf and no asserted predicate on an invalid observation.
//   - window: predetermined inclusive risk end, positive exact grid spacing and knowledge cut;
//     all time coordinates use one signed integer scale. Origin is a confirmed unresolved state.
//
// Returns:
//   - Result: original-index evidence, first decisive or missing tick, prefix availability and
//     count, with explicit label mask; value-only ownership and no retained input references.
//   - error: nil on all six valid outcomes; every error returns exactly Result{}.
//
// Errors:
//   - ErrNilContext, then ctx.Err(), then ErrWindow before reading observations.
//   - ErrGrid, ErrOrder, ErrTime, ErrMask: first malformed row, in that within-row priority;
//     each wraps the sentinel with the original slice index. Classify via errors.Is.
//   - ctx.Err() at later checkpoints, preserving cancellation or deadline identity.
//
// Determinism:
//   - Both passes visit ascending original indices; no sorting, interpolation or stop priority.
//   - Poll context at entry, at the start of each pass, before indices 0,256,... and before
//     successful publication. A detected failure cannot publish a partial result.
//
// Complexity:
//   - Time O(n+1), Space O(1) including validation and publication, for n supplied rows;
//     independent of the theoretical number of ticks. The successful path needs no heap allocation.
//
// Notes:
//   - Independent calls on stable read-only input may run concurrently; concurrent mutation is
//     unsupported. A new source revision is a new call, not a mutation of previously known labels.
//   - Cancellation after the final successful poll does not retroactively revoke publication.
//   - No prices, intrabar order, execution, PnL, source authentication or system clocks are inferred.
//
// AI-Hints:
//   - Never read TargetWon without LabelValid; use Result.BinaryLabel for safe projection.
//   - Never convert an old absent row into Censored or prefer Stop when both predicates are true.
//   - Do not discard a malformed suffix, shorten the declared risk window after an early event,
//     or use the event coordinate instead of KnownAt for training admission.
func Evaluate(ctx context.Context, observations []Observation, window Window) (Result, error) {
	// Stage 1: a nil interface cannot be queried for cancellation.
	if ctx == nil {
		return Result{}, ErrNilContext
	}
	// Existing cancellation wins over window and observation errors.
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	// Establish signed range and lattice invariants before accessing any observation.
	g, err := validateWindow(window)
	if err != nil {
		return Result{}, err
	}
	// Admit the full source in original order, even beyond an early witness.
	if err = validateRows(ctx, observations, window, g); err != nil {
		return Result{}, err
	}
	// Stage 2: delegate all classification and prefix arithmetic to the sole kernel.
	r, err := scan(ctx, observations, window)
	if err != nil {
		return Result{}, err
	}
	// Stage 3: discard even an early successful witness if cancellation is now observed.
	if err = ctx.Err(); err != nil {
		return Result{}, err
	}
	// Publish the complete detached result only after all admission gates succeeded.
	return r, nil
}

// EvaluateAt evaluates an episode at an explicitly supplied knowledge cutoff.
// It is a convenience for comparing independent snapshot revisions on an unchanged risk grid.
// Implementation:
//   - Stage 1: Replace only AsOf in the value copy of window.
//   - Stage 2: Delegate complete validation and witness selection to Evaluate.
//   - Stage 3: Return its result and error unchanged.
//
// Behavior highlights: no filtering of future rows, no modification of Origin, End or Step.
// Inputs:
//   - ctx: usable non-nil context.
//   - observations: caller-selected read-only snapshot already available by asOf.
//   - window: predetermined risk grid; its existing AsOf is replaced for this call only.
//   - asOf: explicit inclusive knowledge cutoff on the same signed time scale.
//
// Returns: the same detached Result and error as Evaluate with window.AsOf=asOf.
// Errors: identical categories, precedence and cancellation behavior to Evaluate.
// Determinism: exactly the canonical two-pass traversal for the selected snapshot.
// Complexity: Time O(n+1), Space O(1); no row filtering or copying.
// Notes: the original window is unchanged; a new cutoff alone cannot repair a gap.
// AI-Hints:
//   - Build the available snapshot upstream. Passing later evidence to an earlier cutoff is
//     ErrTime, not a request to silently discard it.
//   - Keep the old result and source revision for replay; do not backdate a late label.
func EvaluateAt(ctx context.Context, observations []Observation, window Window, asOf int64) (Result, error) {
	// Change only the knowledge coordinate in the local window copy.
	window.AsOf = asOf
	// Preserve the canonical admission and classification semantics.
	return Evaluate(ctx, observations, window)
}
