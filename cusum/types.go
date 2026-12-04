// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines the public numerical, result, and continuation types.
// This file owns configuration units, event semantics, state invariants, and detached result helpers.
package cusum

// Options fixes the baseline and both decision parameters for one detector.
// All fields are finite; Scale and Threshold are positive, Allowance is nonnegative.
//
// Implementation:
//   - Stage 1: Validate the entire value before construction or batch admission.
//   - Stage 2: Canonicalize signed zeros and freeze a copy inside the stream.
//   - Stage 3: Require numeric configuration identity when restoring into an existing stream.
//
// Behavior highlights:
//   - No baseline fitting, implicit defaults, or warm-up period.
//
// Inputs:
//   - Center and Scale share observation units; Allowance and Threshold are dimensionless.
//
// Returns:
//   - Detached value configuration; ErrOption on invalid fresh admission.
//
// Determinism:
//   - Equal admitted configurations produce identical initial states.
//
// Complexity:
//   - Time O(1) to validate; Space O(1).
//
// Notes:
//   - The zero value is invalid; changing any parameter requires a newly configured detector.
//
// AI-Hints:
//   - Fit Center/Scale only on information available before the monitored period.
//   - Do not assume Scale is necessarily a standard deviation; its calibration is caller-owned.
type Options struct {
	// Center is the expected baseline level in physical observation units.
	// Any finite signed value is valid, and signed zero is canonicalized on admission.
	Center float64

	// Scale is the positive finite reference scale in the same units as Center.
	// Positive subnormals are allowed; a normalized quotient may still overflow.
	Scale float64

	// Allowance is the nonnegative reference slack k, expressed in normalized units.
	// Zero permits accumulation without a per-row allowance subtraction.
	Allowance float64

	// Threshold is the strictly positive finite decision boundary h in normalized units.
	// A rounded candidate equal to this value triggers an event.
	Threshold float64
}

// Side identifies which accumulator crossed its threshold.
// Its sign denotes evidence direction relative to Center, not a trade action.
// Implementation: Compare Positive first, then Negative after both candidates are finite.
// Returns: Up or Down in every emitted event; zero is not an emitted direction.
// Determinism: Up has explicit priority; simultaneous crossing is unreachable in admitted states.
// Complexity: Time O(1), Space O(1).
// AI-Hints: Down on an absolute-error series means a decrease in error, not a bearish signal.
type Side int8

const (
	// Down denotes a crossing by the nonnegative lower-direction accumulator.
	// The score itself remains positive; the direction is encoded separately.
	Down Side = -1

	// Up denotes a crossing by the upper-direction accumulator.
	// The kernel checks this direction first after rounding and range validation.
	Up Side = 1
)

// Event records a threshold crossing known at the current admitted observation.
// Its Score is the finite rounded pre-reset accumulator, not a probability or an estimated onset.
//
// Implementation:
//   - Stage 1: Compare both finite candidates against the inclusive threshold.
//   - Stage 2: Capture the absolute index, side and triggering score.
//   - Stage 3: Reset both saved accumulators before publishing the detached event.
//
// Behavior highlights:
//   - At most one event per valid observation; gaps never emit.
//
// Returns:
//   - Value with Index >= 0, Side in {Up, Down}, and Score >= Threshold.
//
// Determinism:
//   - Input index order, with explicit Up-before-Down comparison.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Event{} alone is not an alarm; Push's bool distinguishes publication from silence.
//
// AI-Hints:
//   - Never backdate Index to an inferred onset or interpret Score as confidence.
type Event struct {
	// Index is the absolute zero-based observation slot, including masked gaps.
	Index int64

	// Side identifies which accumulator reached the threshold.
	Side Side

	// Score is the rounded pre-reset accumulator in normalized units.
	Score float64
}

// stateVersion identifies the arithmetic and continuation ABI stored in State.Version.
// An incompatible version is rejected rather than silently interpreted under another recurrence.
const stateVersion uint16 = 1

// State is the detached version-1 continuation record of a Stream.
// All fields are values and preserve exactly the numerical information required for the next Push.
//
// Implementation:
//   - Stage 1: Snapshot or a batch result copies the committed record by value.
//   - Stage 2: Restore or NewFromState validates configuration, version, index, and sums.
//   - Stage 3: Canonicalize signed zeros and publish only after admission succeeds.
//
// Behavior highlights:
//   - Next >= 0, both sums finite in [0,h), and both zero at Next == 0.
//   - Next == MaxInt64 is a valid exhausted record, not an advanceable state.
//
// Inputs:
//   - Matching admitted Options for Restore; self-contained Options for NewFromState.
//
// Returns:
//   - Detached value with no slices, maps, pointers, or hidden compensation.
//
// Errors:
//   - ErrState for malformed or incompatible records; ErrRange on a later exhausted Push.
//
// Determinism:
//   - Identical state bits and admitted suffix yield identical replay.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Structural validity does not authenticate the source, event delivery, or historical reachability.
//
// AI-Hints:
//   - Persist source/model identity, offset, revision, and round-trip exact floats externally.
//   - Both sums may be positive; do not add a mutual-exclusion invariant.
type State struct {
	// Version identifies the continuation format (currently 1).
	Version uint16

	// Options is the immutable baseline and decision policy used to produce this state.
	Options Options

	// Next is the absolute slot index for the next admitted observation or gap.
	Next int64

	// Positive is the upper-direction committed accumulator, strictly below Threshold.
	Positive float64

	// Negative is the lower-direction committed accumulator, strictly below Threshold.
	Negative float64
}

// Stream owns the committed state of one chronological CUSUM detector.
// Construct it with New or NewFromState; its zero value is not configured.
//
// Implementation:
//   - Stage 1: Freeze a validated configuration and initial or restored state.
//   - Stage 2: Push computes one local candidate; PushBatch scans a private stream copy.
//   - Stage 3: Commit only after successful validation and arithmetic (and final batch cancellation check).
//
// Behavior highlights:
//   - No retained inputs, event history, global mutable state, or internal locks.
//   - Successful Push has bounded binary64 workspace and zero heap allocations.
//
// Inputs:
//   - One chronological sequence with a single fixed baseline and validity policy.
//
// Returns:
//   - Events, detached snapshots, or structured chunk results.
//
// Errors:
//   - ErrInput on nil/unconfigured mutation; other categories follow the selected operation.
//
// Determinism:
//   - Exact index-ordered transitions and version-1 rounding.
//
// Complexity:
//   - O(1) retained state; O(1) time and workspace per Push; O(n) chunk time and O(e+1) output space.
//
// Notes:
//   - One owner; concurrent access to the same stream requires external synchronization.
//
// Nilability:
//   - Nil mutation is rejected; Snapshot returns a zero State for nil or unconfigured receiver.
//
// AI-Hints:
//   - Keep independent streams per source/model and coordinate durable event delivery externally.
type Stream struct {
	state State // The sole committed state; candidate computation never aliases it.
}

// Result is the detached batch artifact produced by Analyze and Stream.PushBatch.
// It couples the chronological event sequence with the exact post-scan continuation.
//
// Implementation:
//   - Stage 1: Collect at most one event per admitted absolute index.
//   - Stage 2: Preserve the committed state after the last row, including silent rows and gaps.
//   - Stage 3: Publish only after the final cancellation check succeeds.
//
// Behavior highlights:
//   - A successful result always has a non-nil Events slice, even when empty.
//   - No result is returned on any admission, numeric or cancellation failure.
//
// Returns:
//   - A caller-owned artifact; no input or live Stream aliases are retained.
//
// Determinism:
//   - Events are ordered by absolute index; Final preserves version-1 state bits.
//
// Complexity:
//   - Storage O(e+1) for e events; Clone requires O(e+1) time and space.
//
// Notes:
//   - Fields are caller-mutable. Mutation may invalidate the artifact; Restore revalidates Final.
//   - The zero Result value is not a published detector result.
//
// Nilability:
//   - IsNil and Clone are nil-safe and do not dereference a nil receiver.
//
// AI-Hints:
//   - Silence is not failure; do not use len(Events)==0 as a nil-result test.
//   - Final is a numeric continuation, not proof of source identity or durable delivery.
type Result struct {
	// Events contains the caller-owned threshold crossings from this scan only.
	// Indices remain absolute, even when the scan starts from a restored state.
	Events []Event

	// Final is the detached state immediately after all successfully consumed slots.
	// It includes silent observations and resets and can be passed to Restore or NewFromState.
	Final State
}

// IsNil reports whether the result receiver is nil.
// It implements the structural core.Nilable contract without reflection or dereferencing.
//
// Implementation:
//   - Stage 1: Compare the receiver against nil and return the boolean.
//
// Behavior highlights:
//   - A typed-nil receiver is safely recognized inside a Nilable interface.
//
// Returns:
//   - bool: true exactly when r == nil; no errors.
//
// Determinism:
//   - Pointer identity only, independent of the number of events.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Use IsNil for interface-wrapped optional results, not a slice-length check.
func (r *Result) IsNil() bool {
	return r == nil // No field access; safe for typed-nil interfaces.
}

// Clone copies a result into a detached artifact with independent event storage.
// It preserves the exact order, score bits, final state, and nil/empty slice distinction.
//
// Implementation:
//   - Stage 1: Return nil for a nil receiver.
//   - Stage 2: Copy the scalar continuation and duplicate non-nil Events storage.
//   - Stage 3: Publish the independent result.
//
// Behavior highlights:
//   - Mutating a cloned event or state does not affect the original artifact.
//
// Returns:
//   - *Result: nil for nil receiver; otherwise a detached copy, without revalidation.
//
// Determinism:
//   - Preserves all event and state bits, including caller modifications.
//
// Complexity:
//   - Time O(e+1), Space O(e+1) for e events.
//
// Notes:
//   - Concurrent mutation of the source result during copying is unsupported.
//
// AI-Hints:
//   - Use Clone for independent consumers, not to authenticate or repair mutated records.
func (r *Result) Clone() *Result {
	if r == nil {
		return nil // Nil remains absence, not successful silence.
	}
	clone := *r // Copy Final by value and preserve the nil slice initially.
	if r.Events != nil {
		clone.Events = make([]Event, len(r.Events)) // Non-nil empty remains non-nil.
		copy(clone.Events, r.Events)                // Event fields contain no nested references.
	}
	return &clone // No event backing array is shared.
}
