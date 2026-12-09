// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines configuration, event, continuation and result contracts.
// This file owns caller-visible data and nilability; detection policy stays in the kernel.
package pivots

// Options fixes the retrospective left and confirmation right shoulders.
// Both are counts of observations, including masked observations in the index grid.
//
// Implementation:
//   - Stage 1: the caller chooses explicit positive shoulders.
//   - Stage 2: admission checks W=Left+Right+1 before computing the derived width.
//   - Stage 3: New freezes a value copy; batch calls use their own immutable copy.
//
// Behavior highlights:
//   - Both fields must be positive; W must fit int and int64.
//   - The zero value is invalid; no defaults or symmetric-window inference exist.
//
// Inputs:
//   - Left, Right: observation counts, not timestamps, durations or price units.
//
// Returns:
//   - Passed by value to the facade; no reference to mutable caller configuration.
//
// Errors:
//   - New and DetectResult reject invalid options with ErrOption.
//
// Determinism:
//   - Equal field values define identical candidate windows and confirmation lag.
//
// Complexity:
//   - Constant-size value; validation is O(1).
//
// Notes:
//   - DetectSymmetric and NewSymmetric explicitly assign the same shoulder to both fields.
//
// AI-Hints:
//   - Right is a delay in observation indices, not a duration or lookback alone.
//   - A larger Left does not authorize earlier publication at a candidate's Index.
type Options struct {
	Left  int // Number of observations strictly before the candidate; >=1.
	Right int // Number of observations strictly after the candidate; >=1.
}

// Kind classifies one strict extremum in a fully valid window.
// Zero is reserved for the absence of an event; there is no tie-breaking mode.
//
// Behavior highlights:
//   - Peak and Trough are mutually exclusive because a complete window has neighbors.
//   - The zero value is not a third event kind.
//
// Determinism:
//   - The numeric identifiers are fixed by the public contract.
//
// Complexity:
//   - Constant-size value.
//
// AI-Hints:
//   - Do not use a zero Event as a valid zero-valued observation or pivot.
type Kind uint8

const (
	// Peak denotes a value strictly greater than every other value in the window.
	// Equal competing maxima suppress publication rather than choosing a winner.
	Peak Kind = 1

	// Trough denotes a value strictly smaller than every other value in the window.
	// Equal competing minima suppress publication rather than choosing a winner.
	Trough Kind = 2
)

// Event carries the location and first mathematically possible confirmation of a pivot.
// The two indices belong to the original scalar observation grid, including gaps.
//
// Implementation:
//   - Stage 1: a complete valid window closes at j.
//   - Stage 2: only i=j-Right is tested against both strict extrema.
//   - Stage 3: emit a value record containing i, j, kind and the exact candidate value.
//
// Behavior highlights:
//   - Index>=Left, KnownAt=Index+Right; Value is finite and zero is positive.
//   - At most one event per KnownAt; zero Event is meaningful only with ok=false.
//
// Returns:
//   - Detached value type with no references to engine or input memory.
//
// Determinism:
//   - Exact float64 ordering, no equality tie-break; increasing KnownAt in batches.
//
// Complexity:
//   - Constant-size value.
//
// Notes:
//   - The detector does not attach a source identity or a calendar timestamp.
//
// AI-Hints:
//   - Gate decisions by KnownAt, never Index. Price and release-time provenance
//     belong to the caller; these are observation indices, not timestamps.
//   - Value==0 is valid; check the event kind or the Push ok flag, not Value.
type Event struct {
	Kind    Kind    // Strict maximum (Peak) or strict minimum (Trough).
	Index   int64   // Zero-based original coordinate of the extremal observation.
	KnownAt int64   // Zero-based coordinate of the final required right observation.
	Value   float64 // Exact finite candidate value, with signed zero normalized.
}

// State is the versioned, detached continuation artifact of one stream.
// It reconstructs exact comparison state from the valid suffix, not prior events.
//
// Implementation:
//   - Stage 1: Snapshot copies the chronological valid suffix and stream metadata.
//   - Stage 2: Restore validates the format, option identity and suffix admission.
//   - Stage 3: rebuild independent queues and replace the receiver on success.
//
// Behavior highlights:
//   - Version=1, Next>=0; Tail length <= min(W-1,Next).
//   - Tail contains chronological finite values at [Next-len(Tail),Next).
//   - Snapshot emits canonical +0; Restore also accepts and normalizes -0.
//
// Inputs:
//   - Restore requires matching Options and a structurally valid state.
//
// Returns:
//   - An independently owned snapshot; Restore copies its values into private rings.
//
// Errors:
//   - ErrState for invalid structure; ErrRange for unrepresentable storage during replay.
//
// Determinism:
//   - Replay in ascending original index order; no historical event re-emission.
//
// Complexity:
//   - O(len(Tail)) storage, at most O(W); copying and replay take O(len(Tail)) time.
//
// Notes:
//   - Next==MaxInt64 is a valid exhausted checkpoint, not permission for another Push.
//   - State may be serialized externally; it does not contain emitted-event offsets.
//
// AI-Hints:
//   - State is not authenticated provenance; persist instrument, series, cutoff,
//     source revision and grid separately. Never splice tails across instruments.
//   - Persist published-event offsets with the checkpoint for caller-side replay deduplication.
type State struct {
	Version uint16    // Continuation format version; configured snapshots use 1.
	Options Options   // Exact shoulder identity of the originating stream.
	Next    int64     // Next original index; MaxInt64 denotes exhaustion.
	Tail    []float64 // Detached valid suffix in chronological order; at most W-1 values.
}

// Result is the canonical detached batch artifact.
// Events contains only confirmed extrema in increasing KnownAt order.
//
// Implementation:
//   - DetectResult publishes this carrier only after admission and successful computation.
//   - Detect transfers its Events slice directly; kind projections preserve event bits.
//
// Behavior highlights:
//   - One event per confirmation coordinate at most; no provisional or placeholder events.
//   - The zero Result value is not proof of a completed detection call.
//
// Returns:
//   - DetectResult returns a non-nil Result with a non-nil Events slice on success,
//     even for empty input; nil on any failure.
//   - The caller owns Events and may modify it; no engine retains its storage.
//
// Determinism:
//   - A published successful artifact follows ascending KnownAt until edited by its owner.
//
// Complexity:
//   - O(e) storage for e events; accessing the slice header is O(1).
//
// Nilability:
//   - IsNil is safe on a nil *Result, satisfying core.Nilable structurally.
//
// Notes:
//   - Concurrent reads are safe if no caller mutates the result.
//
// AI-Hints:
//   - An empty successful result is not a nil result or an unconfirmed event.
//   - IsNil tests pointer presence, not event readiness, source identity or field validity.
type Result struct {
	Events []Event // Caller-owned sparse ledger; strictly increasing KnownAt on publication.
}

// IsNil reports whether the result pointer is nil.
// It implements core.Nilable without a dependency on graph storage or reflection.
//
// Implementation:
//   - Compare the receiver directly with nil; never dereference it.
//
// Behavior highlights:
//   - A typed nil *Result in an interface reports true.
//   - A non-nil Result reports false even if Events is nil or empty.
//
// Inputs:
//   - r: possibly nil receiver.
//
// Returns:
//   - true exactly when r is nil; does not inspect Events.
//
// Determinism:
//   - Depends only on receiver presence, not mutable slice contents.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - Do not replace the error check or a readiness check with IsNil.
func (r *Result) IsNil() bool {
	return r == nil
}
