// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof provides deterministic causal bitemporal alignment for irregular
// observation streams. Join selects an original observation index for each
// decision, independently of the caller's numeric payload.
//
// # Clock and ordering laws
//
// A call covers one source and session on a common nonnegative int64 nanosecond
// clock. EventNS <= AvailableNS; DecisionNS and MaxAgeNS are nonnegative.
// Observations strictly increase by (AvailableNS, EventNS, Revision); equal
// delivery keys are rejected. Queries are nondecreasing; equal decisions are
// legal. Among rows with AvailableNS <= DecisionNS, the winner maximizes
// (EventNS, Revision, AvailableNS). All eligible rows, including a complete
// equal-availability batch, are consumed before classifying a decision.
// Repeated event/revision identities at different delivery times require
// identical payload and validity in the caller's source history.
//
// # Classification and numerical policy
//
// Missing denotes no winner (Index=-1, AgeNS=0). An invalid winner is Invalid
// regardless of age; it must not be replaced by an earlier valid version.
// Otherwise age greater than MaxAgeNS is Stale, and age at or below the bound
// is Ready. AgeNS is DecisionNS-EventNS, an exact, representable difference.
// MaxAgeNS=0 requires exact event-time freshness. Status zero is not emitted.
// A valid numeric zero in the caller's payload is not a missing observation.
//
// # Admission and error law
//
// Nil context, completed context, options, size budgets, all observations,
// then all queries are checked in that order, subject to cancellation polling.
// Clock errors precede order errors at each row; observation errors precede
// query errors. All rows, including future suffixes, are validated. Count
// limits are positive and output payload size must fit int before allocation.
// Errors wrap sentinels for errors.Is, without exposing input field values.
// Cancellation preserves context.Err and any distinct context.Cause. No
// partial result is returned; cancellation is polled at phase boundaries,
// at most every 256 loop items, and immediately before publication. A context
// interface containing an unusable typed-nil implementation is outside the
// contract. No hard real-time cancellation guarantee is made.
//
// # Cost, ownership and concurrency
//
// Join takes O(n+q) time, O(1) working space beyond the detached O(q) result.
// Nil and empty slices are equivalent; empty success returns a non-nil result
// and non-nil empty Matches with Consumed=0. Consumed counts all eligible
// delivery rows at the last decision, not just winners or validated rows.
// The input slices are borrowed read-only until return; concurrent mutation
// is unsupported. No input storage or context is retained. Each result owns
// its scalar matches and permits parallel reads, not concurrent writes.
// At returns a scalar copy; its boolean means a query cell exists, not Ready.
// IsNil implements the core.Nilable method set structurally, with no graph
// dependency. An allocated zero-value or empty success is not nil.
// There is no shared mutable algorithm state or lock. On structurally valid
// inputs, future-only changes leave all earlier matches unchanged.
//
// # Facades and non-goals
//
// Join is the canonical batch entry point with explicit Options. JoinAt
// delegates one decision to Join and preserves the complete result, including
// Consumed; use Join for many decisions to avoid repeated admission. JoinExact
// delegates with MaxAgeNS=0 and explicit count limits. Neither wrapper changes
// ordering, failure precedence, validation, cancellation, or ownership.
//
// # Non-goals and composition
//
// The caller owns source identity, session reset, clock normalization, payload
// validation, revision identity, durable evidence, and freshness policy. Join
// does not sort, deduplicate, resample, fill gaps, compute returns, implement
// trade policies, or prove that a source timestamp reflects actual release.
// It does not expose a streaming continuation. Compose with series only on
// admitted contiguous runs, preserving missing cells and original coordinates.
//
// AI-Hints:
//   - Never prefilter invalid revisions or choose by delivery time alone.
//   - Never add age to event time; that sum can overflow at MaxInt64.
//   - Do not ignore future structural errors merely because they cannot win.
//   - Do not split a session into independent calls and assume the same winner.
package asof
