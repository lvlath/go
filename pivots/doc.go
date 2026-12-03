// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots detects confirmed strict local extrema on one scalar series.
// It separates the location of a pivot from the index at which it becomes known.
//
// # Scope and mathematical law
//
// Options fixes positive Left and Right shoulders. The complete window has
// W=Left+Right+1 observations. At step j, only i=j-Right can be confirmed.
// A Peak requires x[i] > every other value in [i-Left,j]; a Trough requires
// x[i] < every other value. Equality with any competing extremum suppresses
// that event. Event.Index=i and Event.KnownAt=j are zero-based int64 indices.
// No event is available before j, including at an incomplete right edge.
//
// # Non-goals and composition
//
// The package does not infer calendars, resample observations, fill gaps, detect
// double turns, select trade actions, or establish when a data vendor released
// a bar. It has no Flush and no graph or matrix dependency. Callers align closed
// observations (for example from series), and supply the events to downstream
// feature consumers using KnownAt. Separate high, low and close streams.
//
// # Shape, numeric and error laws
//
// A nil mask admits every observation; a non-nil mask must match the input size.
// Every false flag consumes an index, invalidates the current window, and restarts
// warm-up. Masked payloads are ignored, even NaN and infinity. Valid values must
// be finite. Negative values, subnormals and both zeros are accepted; published
// zeros are positive. Comparisons use exact float64 ordering, without arithmetic
// on values or a tolerance. Options have no implicit defaults.
//
// DetectResult is canonical; Detect projects its slice. DetectSymmetric and
// NewSymmetric assign an explicit common shoulder, not a default width.
// DetectPeaks and DetectTroughs select a stable subsequence of canonical events
// after complete validation, with cancellation checks and detached subset storage.
// These projections use O(n+e) time and O(min(W,n)+e) transient storage, where
// e counts both kinds before filtering; use DetectResult once when both are needed.
// Valid empty histories
// and histories without extrema return non-nil empty Events. Error precedence:
// context (nil, canceled), options, shape, numeric validation, then computation.
// The batch polls context on entry and at most every 256 observations in each
// pass, including completion. Any error discards the result. Use errors.Is with
// package sentinels or the context error. Stream errors preserve committed state;
// an exhausted Next counter is rejected before numeric validation.
//
// # Determinism, resources and ownership
//
// A shared kernel uses two monotone circular queues retaining equal candidates
// and exact front multiplicity, plus a chronological tail. The batch takes
// O(n+e) time and O(min(W,n)) auxiliary space, excluding O(e) result storage.
// No working window is allocated when n<W. Push is amortized O(1) and uses
// O(min(W,n)) retained storage after n observations. Storage grows geometrically
// up to W. Push allocates nothing once the ring capacities cover actual occupancy;
// the first complete window alone does not guarantee that every ring is fully grown.
// A single operation may take
// O(W) time. Representability checks are not an operating-system memory budget;
// fatal runtime allocation failure is not recoverable by this API.
//
// Inputs are read-only for the duration of a call, outputs are detached. Result
// implements IsNil. New is required for Stream; do not copy a configured stream.
// A stream has one owner, with no locks or concurrent mutation support. Independent
// streams and batches on immutable input may execute concurrently. Snapshot is
// a same-owner detached copy; Restore validates and replaces atomically on success.
// State version 1 stores only the last min(W-1, valid suffix length) observations
// in order, plus Next and Options. Replay takes O(len(Tail)) time and storage.
//
// # AI-Hints
//
//   - Use KnownAt<=decisionIndex, never Index<=decisionIndex, for causal decisions.
//   - Do not prune equal extrema, use epsilon comparisons, or repair masked gaps.
//   - Do not allocate W eagerly, or bypass valid-value checks on short histories.
//   - Do not equate a structurally valid snapshot with authenticated data provenance.
package pivots
