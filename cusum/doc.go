// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum implements correctly rounded two-sided tabular cumulative-sum
// change detection relative to a fixed baseline, with causal events and
// transactional scalar and chunk continuation.
//
// # Domain and scope
//
// The caller supplies a chronological scalar sequence and a frozen Options value.
// Center and Scale have observation units; Allowance and Threshold have units of
// Scale (dimensionless after normalization). All four fields must be finite;
// Scale and Threshold are strictly positive, Allowance is nonnegative. The zero
// Options value is invalid. New starts at index zero with both accumulators zero.
// Analyze returns a detached Result containing sparse Events and the complete
// Final State. Detect returns only the events from the same scan, without a result
// header. AnalyzeStandardized explicitly selects Center=0 and Scale=1; it does
// not estimate normalization parameters. Stream accepts one slot with Push or a
// complete transactional chunk with PushBatch.
//
// An Event reports a threshold crossing on the current valid slot, with absolute
// zero-based int64 Index, Up or Down Side, and finite pre-reset Score. There is
// no minimum history beyond the first valid observation. Silence is not proof of
// stationarity. A crossing is evidence relative to the supplied baseline, not a
// posterior regime probability, an estimated historical onset or a trade decision.
//
// # Non-goals
//
// The package does not estimate Center, Scale, distribution, false-alarm rate or
// change magnitude, select k/h, adapt a baseline, detect all changes in variance
// or distribution, perform retrospective segmentation, infer a time grid or
// calendar, fill missing values, authenticate checkpoints or execute actions.
// Caller-side preprocessing and model release are independent of the detector.
//
// # Numerical contract (version 1)
//
// For each admitted observation compute z = RN64((x-Center)/Scale). From the
// previous stored binary64 values P and N compute the two candidates:
//
//	p = max(0, RN64(P + z - Allowance))
//	n = max(0, RN64(N - z - Allowance))
//
// RN64 means one rounding of the complete exact expression to nearest binary64,
// ties to even. First round z, then round each complete three-term expression
// independently using that rounded z; there is no hidden cross-step compensation.
// The finite domain includes subnormals. A wide intermediate is not overflow if
// the specified rounded result is finite. Both candidate magnitudes must be
// finite before checking a crossing; rounded infinite z or either infinite
// nonnegative candidate is ErrRange. A mathematically negative candidate clipped
// to zero does not cause overflow. Canonical zero is positive zero, including
// stored Center, Allowance and accumulators. Underflow to zero is allowed.
//
// Identity operations and certified exact intermediates admit direct float64
// arithmetic. Other cases use bounded 35-word integer magnitudes, exact quotient
// remainder and guard/sticky ties-to-even rounding. This is the same numerical
// policy, not an approximation mode. For example, opposite MaxFloat64 inputs
// with Scale=MaxFloat64 can normalize to 2 without intermediate overflow.
//
// Test p >= Threshold before n >= Threshold. At most one event is emitted;
// after either crossing reset BOTH sums to zero, otherwise store p and n. Every
// committed state has 0 <= Positive, Negative < Threshold. For z >= 0 the
// negative sum cannot increase, and for z <= 0 the positive sum cannot increase;
// thus both cannot cross together from a structurally admitted state. The explicit
// Up-first comparison is retained. Batch, scalar and chunk scans share this step.
//
// # Admission, gaps and error law
//
// A nil mask admits every row; any non-nil mask must have exactly len(x) elements,
// including when either slice is empty. A false mask consumes one absolute index,
// ignores all payload bits (including NaN/Inf), resets both sums and emits nothing.
// It is not a numeric zero or a skipped index. A valid non-finite observation is
// ErrValue. Fresh batch admission is context (nil or already canceled), Options,
// shape, then scan in ascending input order. PushBatch checks context, receiver,
// shape, then scan. Poll context at admission, before rows 256, 512, ... and
// before publication, including empty input. Cancellation is cooperative; a row
// error between polls is not replaced by a subsequent cancellation check.
//
// Use errors.Is for ErrInput (nil context or nil/unconfigured Stream), ErrOption
// (fresh configuration), ErrShape (mask), ErrValue (valid non-finite observation),
// ErrRange (rounded numeric, index or event-capacity exhaustion) and ErrState
// (malformed or incompatible saved state). Context errors propagate unchanged.
// Row failures report the absolute index; batch event-capacity exhaustion is a
// batch-level ErrRange. Supply a usable context.Context, not an arbitrary typed-nil
// implementation. Next == math.MaxInt64 rejects any further slot, even a gap;
// an empty chunk may still succeed because it consumes no slots.
//
// Push returns Event{}, false, err on failure and never commits a rejected slot.
// Analyze and PushBatch return nil Result on any error; Detect returns nil events.
// Successful empty input or silence has a non-nil empty event slice. PushBatch
// scans a value copy and commits only after the entire chunk and final context
// check succeed; neither provisional events nor state escape on failure. Retry
// a corrected rejected chunk in full; scalar Push retries just its rejected slot.
//
// # Ownership, nilability and continuation
//
// Inputs are read-only during calls and never retained. Events are caller-owned,
// Final is a detached value, and Result.Clone copies the event backing array
// without changing nil versus empty slice semantics. Result.IsNil implements
// core.Nilable structurally, without a core import or field dereference; a non-nil
// result is not itself evidence of validation. Clone on a nil receiver returns nil.
// No global mutable state or internal locking exists. Independent streams and
// fresh batches may run concurrently with stable inputs. One owner must serialize
// all operations on an individual Stream, including Snapshot; transactionality
// is not synchronization. Snapshot is a strict value copy under this ownership law.
//
// State.Version is 1; State contains only values. Restore requires matching
// canonical constructor Options, finite sums in [0,Threshold), Next >= 0, and
// both sums zero when Next == 0. Both sums positive is allowed. Signed zeros are
// canonicalized; invalid State returns ErrState without mutation. NewFromState
// validates the same structural invariants but takes configuration from the
// snapshot itself, not an independently trusted configuration. Nil/unconfigured
// Push, PushBatch and Restore reject admission; Snapshot returns State{}.
//
// Persist float64 bits or round-trip-safe numbers and an exact int64 cursor,
// with source/grid, feature units, model/calibration revision and committed output
// cursor in a caller-owned authenticated envelope. Structural validity does not
// establish history, authenticity or delivery semantics. Changed observations
// require replay from a verified earlier state; changing baseline parameters
// requires a new stream and explicit index/time mapping.
//
// # Complexity and composition
//
// New, NewFromState, Push, Snapshot, Restore and Result.IsNil take O(1) time and
// space for binary64; the exact path has a larger constant than the direct path.
// Successful Push uses no internal heap allocation. Analyze, Detect,
// AnalyzeStandardized and PushBatch take O(n) time and O(e+1) space, where n is
// input slots and e emitted events. Event storage grows geometrically subject to
// the conservative math.MaxInt/24 element bound; this is not a RAM or OOM guarantee.
// Result.Clone takes O(e+1) time and space. Output headers, serialization and
// caller-side data preparation/delivery have separate costs.
//
// Compose only aligned, available observations: series.LogReturns publishes
// Values/Valid on positive contiguous price input; prepare missing slots and
// post-gap return readiness outside that transform. Fit the baseline on prior
// training observations (e.g. stats), not holdout. For forecast loss, use the
// matched target's actual publication time. Join morphology at finalized OHLC,
// pivots at KnownAt and doubleturn at BreakAt, all gated by actual availability.
// These are caller-side data flows, not cusum import dependencies.
//
// # AI-Hints
//
//   - Do not replace exact normalization by independently rounded x/Scale and
//     Center/Scale, nor accept a finite but inexact numerator as certified.
//   - Do not split the recurrence into two rounded updates, saturate overflow,
//     add a compensation field, or compare with an epsilon threshold.
//   - Do not keep the non-triggering accumulator on an event; gaps reset both.
//   - Do not drop masked slots or coerce them to valid zero; map event indices
//     to actual observation/label availability, never to inferred shift onset.
//   - Do not use NewFromState as proof of option identity or source authenticity;
//     check the expected configuration and outer source/output cursor first.
//   - Do not publish events from a failed batch or infer exactly-once delivery
//     from numeric rollback. Verify scalar/batch/chunk and restored parity with
//     independent rational oracles and real allocation measurements.
package cusum
