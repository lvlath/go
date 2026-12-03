// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn detects confirmed double tops and double bottoms in completed closes.
// It composes strict local extrema from pivots with an exact geometric gate and
// a subsequent strict neckline crossing, rather than recognizing visual shapes.
//
// # Domain and non-goals
//
// The input is one chronological grid of positive finite closes in consistent
// units. A nil validity mask means all observations exist; false consumes its
// original index and clears both detectors. No interpolation, high/low search,
// trend prediction, trade execution, probability, stop or target is computed.
//
// # Contract laws
//
// The most recent three consecutive pivot emissions A,B,C are tested without
// skipping repeated kinds. C.Index-A.Index lies in the inclusive separation
// interval. The symmetry test is abs(A-C)<=Tolerance*max(A,C). For a top,
// min(A,C)-B>=MinDepth*min(A,C); for a bottom, B-max(A,C)>=MinDepth*B.
// All comparisons refer to exact binary64 input values as real numbers, with
// no epsilon, rounded ratio, or rounded subtraction of the policy from one.
//
// A candidate first exists at C.KnownAt. On bar j the old candidate expires if
// j-C.KnownAt>MaxWait; otherwise a crossing requires 1<=j-C.KnownAt<=MaxWait.
// Top requires prev>=B and current<B; Bottom requires prev<=B and current>B.
// A current equality is not a crossing. On success remove the candidate, then
// consume the newly confirmed pivot; only a qualifying new triple replaces an
// active candidate. At most one event per bar; BreakAt is the decision index.
//
// # Errors and ownership
//
// Batch admission orders context, options, mask, non-finite prices, nonpositive
// prices and computation. Cancellation is polled every 256 bars and at phase ends.
// All errors return nil batch results. Empty success returns a non-nil ledger.
// Errors classify with errors.Is; no reflection, panic, recover or embedded fixtures.
// DetectResult is the canonical artifact; Detect transfers its event slice. DetectTops
// and DetectBottoms select stable subsequences after the full two-kind transition.
// Input slices are read-only and not retained. Events and snapshots are detached.
// A stream is single-owner; failed Push and Restore preserve committed state.
// Nil/unconfigured Stream methods reject mutation and return zero snapshots.
// Result.IsNil checks pointer presence only. Independent streams are concurrent-safe;
// same-stream concurrent mutation and copying a configured stream are unsupported.
//
// # Complexity and continuation
//
// W=Left+Right+1; batch O(n+e) time, O(min(W,n)+e) space including e emitted events.
// After numeric admission, no nested window grows when n<W+3 or the widest
// possible triple cannot satisfy MinSeparation.
// Push is amortized O(1), worst-case O(W) in nested queue growth/pruning, with O(1)
// additional outer storage. The outer transition and exact predicates allocate no
// heap on success; nested pivots allocates on occupancy growth. Snapshot/Restore
// take O(W) time and space. Version 1 stores the nested suffix, previous close,
// latest FIFO and optional candidate. Restore verifies visible strict-window
// evidence, shared pivot identities, and replacement precedence. Structural
// consistency is not authenticity; source history belongs to the caller.
//
// # AI-Hints
//
// Never check a newly formed candidate on its confirmation bar. Never join at
// C.Index or GeometryKnownAt instead of BreakAt. Never drop same-kind pivots from
// the FIFO, replace exact geometry with rounded ratios, or snapshot on each Push.
// Persist detector version, options, source identity, grid and output offset in
// a caller-owned authenticated envelope. Replay corrected history from a trusted
// checkpoint rather than editing candidate fields.
package doubleturn
