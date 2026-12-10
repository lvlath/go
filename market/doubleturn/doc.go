// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn detects confirmed double tops and double bottoms in completed closes.
// It composes the public pivots.Stream with an exact geometric gate and a later
// strict neckline crossing. A geometric candidate is not yet a published event.
//
// # Domain and scope
//
// Input is one chronological grid of finalized, positive finite float64 closes in
// consistent units. A nil validity mask admits every observation; a non-nil mask
// must match the history length. A false flag ignores all payload bits, consumes
// the original index and clears both layers of continuity. Options are explicit
// and frozen for a stream: positive pivot shoulders with representable width,
// 2 <= MinSeparation <= MaxSeparation, MaxWait >= 1, finite Tolerance in [0,1)
// and MinDepth in (0,1). No defaults, interpolation or gap compression exist.
//
// This is a close-only pattern detector, not a high/low search, preceding-trend
// classifier, probability model, forecast, execution, stop or target engine.
// Timestamps, source revisions, input units and actual availability are caller
// responsibilities. The only algorithm-package dependency is pivots.
//
// # Mathematical and temporal laws
//
// The latest three consecutive pivot emissions A,B,C since a gap are tested
// without skipping repeated kinds. Top is Peak,Trough,Peak; Bottom is the dual.
// C.Index-A.Index must lie in the inclusive separation interval. Let H and L
// be the maximum and minimum endpoint prices and B the middle price. Symmetry
// requires H-L <= Tolerance*H. Top requires B<L and L-B >= MinDepth*L;
// Bottom requires H<B and B-H >= MinDepth*B. These are exact comparisons over
// the real values represented by binary64, not rounded ratios or a rounded
// complement of the depth threshold. A certified FMA sign and a fixed-width
// integer fallback preserve inclusive equality, including subnormal inputs.
//
// GeometryKnownAt equals C.KnownAt = C.Index+Right. Only a subsequent bar j
// may emit an event: 1 <= j-C.KnownAt <= MaxWait. Top requires previous close
// >= B and current close < B; Bottom requires previous close <= B and current
// close > B. Current equality is not a crossing. Being beyond the neckline
// at registration does not qualify; a new strict crossing is necessary.
//
// Each accepted valid bar evaluates and expires or consumes the old candidate
// before registering any new confirmed pivot. A qualifying new triple replaces
// the prior active candidate; a failing triple does not. A previous candidate
// may emit on the same bar on which another registers, but the new one is not
// tested until a later bar. A gap clears the FIFO, active candidate and previous
// close. At most one event is published per bar, in strictly increasing BreakAt
// order, without retraction, provisional publication or Flush. Unchanged valid
// prefixes of successful histories have identical events on those prefixes.
//
// # Public surfaces and admission
//
// DetectResult is the canonical batch artifact; Detect transfers its event
// slice, while DetectTops and DetectBottoms select stable subsequences of the
// full two-kind ledger without changing competition. New constructs an empty
// single-owner Stream. Push returns an event only with ok=true and nil error.
// Snapshot/Restore support exact continuation of a compatible state. Result.IsNil
// reports pointer presence, satisfying core.Nilable without importing graph code.
//
// Batch checks nil/canceled context, options, mask shape, numeric admission and
// computation. Nonfinite valid prices take precedence over nonpositive finite
// prices across the admitted history; masked payloads are ignored. Cancellation
// is polled on entry, every 256 observations or projected events and at phase
// completion. An empty or no-event success owns a non-nil Events slice; any
// batch error returns nil, never a partial ledger. A usable context is required;
// a typed nil implementation is outside the admitted domain.
//
// ErrInput (also ErrNilContext), ErrOption, ErrShape, ErrNonFinite, ErrPrice,
// ErrState and ErrRange classify errors with errors.Is; wrapped dependency
// causes remain recognizable. Push checks receiver, index exhaustion, unmasked
// price and then resource admission. Nil/unconfigured Push and Restore return
// ErrState; Snapshot returns the zero State. The exhausted Next=MaxInt64 state
// may be restored but cannot accept another slot.
//
// # Ownership, concurrency and continuation
//
// Inputs are read-only during batch calls and never retained; successful outputs
// and snapshots are detached. Streams are single-owner without internal locks;
// independent streams/calls may execute concurrently. Copying a configured
// Stream by value or concurrent use of that stream, including Snapshot, is
// unsupported. Failed Push and Restore preserve all committed logical state;
// error atomicity is not synchronization.
//
// State version 1 stores identical Options, nested pivots.State (including its
// Next cursor and valid suffix), prior close/validity, at most three recent
// events and one optional active triple. Next is the next index; stored active
// age is Next-1-C.KnownAt and may equal MaxWait. Restore checks format, options,
// cursor, visible strict-window evidence, shared pivot identities, geometry,
// age and replacement precedence before committing a fresh nested continuation.
// Neither restoration nor serialization proves authenticity or reconstructs
// historical output offsets. Persist source/grid/revision and event publication
// cursor in a caller-owned authenticated envelope; replay corrections rather
// than editing checkpoint geometry.
//
// # Complexity and resource policy
//
// Let W=Left+Right+1, n be observations and e be canonical events. New is O(1)
// time and space. DetectResult and Detect take O(n+e) time with O(min(W,n))
// auxiliary storage and O(e+1) owning ledger storage. After complete numeric
// admission, no nested window grows if n<W+3 or if n-W-1<MinSeparation.
// Directional projections retain full canonical cost transiently and allocate
// a proper subset when necessary. Push is O(1) amortized and O(W) worst case
// due to nested queue pruning/growth; outer state and exact numeric scratch are
// O(1). The outer successful transition allocates no heap; the dependency can
// allocate when capacities grow. Snapshot/Restore are O(1+len(Tail)) time and
// space, bounded by O(W). No capacity depends on MaxWait. Resource admission
// checks representability, not runtime OOM recovery or hard latency.
//
// # AI-Hints
//
//   - Join decisions at BreakAt and actual source availability, never at C.Index
//     or GeometryKnownAt. Do not test freshly registered geometry on the same bar.
//   - Preserve strict current-close crossing, inclusive age/geometry boundaries,
//     and every emitted pivot in the FIFO, even repeated kinds.
//   - Do not round geometric ratios, infer timestamps, compress gaps, disable
//     competing kinds before projection, or snapshot the nested window on every Push.
//   - Restore only compatible source-bound state. Do not infer historical
//     authenticity, signal profitability, trade fills or a calibrated forecast
//     from a structurally valid checkpoint or an emitted event.
package doubleturn
