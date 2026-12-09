// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines the canonical admission boundary and sequential detection facades.
// This file keeps configuration, context, ownership, and publication separate from arithmetic.
package cusum

import "context"

// New creates a detector at absolute index zero with both accumulators zero.
// It freezes a value copy of the supplied baseline for reproducible online detection.
//
// Implementation:
//   - Stage 1: Validate all option domains and canonicalize signed zeros.
//   - Stage 2: Initialize the versioned state with zero index and sums.
//   - Stage 3: Publish a caller-owned stream.
//
// Behavior highlights:
//   - No hidden defaults, baseline estimation, or warm-up period.
//
// Inputs:
//   - opts: finite Center, positive finite Scale/Threshold, nonnegative finite Allowance.
//
// Returns:
//   - *Stream: initialized detector; nil on failure.
//
// Errors:
//   - ErrOption: invalid configuration, before state allocation.
//
// Determinism:
//   - Identical admitted options yield identical initial state bits.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Independent streams may run concurrently; each stream has one owner.
//
// AI-Hints:
//   - Construct a new stream when the training baseline or source identity changes.
func New(opts Options) (*Stream, error) {
	o, err := validateOptions(opts) // Freeze only an admitted configuration.
	if err != nil {
		return nil, err // Never publish an unusable stream.
	}
	return &Stream{state: State{Version: stateVersion, Options: o}}, nil // Remaining fields start at zero.
}

// NewFromState constructs a detector from a compatible, detached continuation record.
// It is convenient when the trusted record itself supplies the frozen configuration.
//
// Implementation:
//   - Stage 1: Validate version, options, index, and accumulator bounds.
//   - Stage 2: Canonicalize signed zeros in a local value copy.
//   - Stage 3: Publish a stream at the saved absolute index.
//
// Behavior highlights:
//   - No observations are replayed, skipped, or inferred during construction.
//
// Inputs:
//   - state: trusted version-1 record, including the original Options.
//
// Returns:
//   - *Stream: detached initialized continuation; nil on failure.
//
// Errors:
//   - ErrState: invalid options, version, index, or accumulator domain.
//
// Determinism:
//   - The same valid record and future observations reproduce the same events.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This does not authenticate the record or compare it against an independent baseline.
//
// AI-Hints:
//   - Use New followed by Restore when an independently trusted configuration must match.
func NewFromState(state State) (*Stream, error) {
	candidate, err := validateState(state, state.Options) // Self-identity, not independent model verification.
	if err != nil {
		return nil, err // A corrupt record cannot initialize a stream.
	}
	return &Stream{state: candidate}, nil // The validated copy owns no caller memory.
}

// Analyze detects chronological threshold crossings and returns the final continuation.
// It is the structured batch facade for callers that need both alarms and a restart boundary.
//
// Implementation:
//   - Stage 1: Admit context, options, and mask shape in that order.
//   - Stage 2: Scan once using the same transition as Push.
//   - Stage 3: Check cancellation and publish the detached result only on success.
//
// Behavior highlights:
//   - Empty and silent inputs produce a non-nil Result with a non-nil empty Events slice.
//   - Final preserves the exact last committed binary64 state, including after gaps.
//
// Inputs:
//   - ctx: non-nil active context, polled every 256 rows and before publication.
//   - x: read-only observations in chronological order, in Center/Scale units.
//   - valid: optional mask; nil admits all rows, otherwise length must equal len(x).
//   - opts: frozen value configuration, with dimensionless Allowance and Threshold.
//
// Returns:
//   - *Result: caller-owned events and final state, or nil on any error.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrOption, ErrShape: admission, in that order.
//   - ErrValue, ErrRange: first failing row, or unrepresentable output capacity.
//   - ctx.Err(): cancellation observed during scan or final publication check.
//
// Determinism:
//   - Absolute input order, exact stage rounding, Up before Down, dual reset.
//
// Complexity:
//   - Time O(n), Space O(e+1) for e emitted events and fixed binary64 workspace.
//
// Notes:
//   - No input retention; independent calls may share read-only inputs concurrently.
//
// AI-Hints:
//   - Use Final to continue without replay; never reconstruct state from the last alarm alone.
func Analyze(ctx context.Context, x []float64, valid []bool, opts Options) (*Result, error) {
	result, err := analyze(ctx, x, valid, opts) // Preserve the shared batch admission and kernel.
	if err != nil {
		return nil, err // No partial artifact escapes the private scan.
	}
	return &result, nil // Only the structured facade needs an escaping result record.
}

// Detect reports chronological crossings without retaining the final continuation.
// It is the event-only projection of Analyze with the same version-1 arithmetic and errors.
//
// Implementation:
//   - Stage 1: Delegate context, configuration, and shape admission to analyze.
//   - Stage 2: Execute the canonical sequential scan.
//   - Stage 3: Publish only the owned event slice, discarding final state metadata.
//
// Behavior highlights:
//   - Non-nil empty slice means successful silence; nil means failure when err is non-nil.
//   - Does not allocate a separate Result object for event-only callers.
//
// Inputs:
//   - ctx: active non-nil context; x: chronological read-only values.
//   - valid: nil for fully valid input or a same-length mask; opts: fixed baseline.
//
// Returns:
//   - []Event: chronological detached events or nil on error.
//
// Errors:
//   - Identical categories, row ordering and context precedence to Analyze.
//
// Determinism:
//   - Bit-identical events to Analyze and sequential Push for the same admitted rows.
//
// Complexity:
//   - Time O(n), Space O(e+1); no input copies or retained stream history.
//
// Notes:
//   - Use Analyze if the final continuation is needed.
//
// AI-Hints:
//   - Do not treat a nil mask as a gap or silently compact false mask positions.
func Detect(ctx context.Context, x []float64, valid []bool, opts Options) ([]Event, error) {
	result, err := analyze(ctx, x, valid, opts) // Keep the projection allocation-free for silence.
	if err != nil {
		return nil, err // Preserve the legacy atomic error contract.
	}
	return result.Events, nil // Transfer ownership of the only published slice.
}

// AnalyzeStandardized detects changes in observations already expressed in fixed scale units.
// It explicitly selects Center=0 and Scale=1 without estimating or changing the caller's data.
//
// Implementation:
//   - Stage 1: Select the identity normalization and supplied decision parameters.
//   - Stage 2: Delegate all admission and scanning to Analyze.
//   - Stage 3: Return the complete result unchanged.
//
// Behavior highlights:
//   - The identity normalization avoids additional preprocessing or fitting.
//
// Inputs:
//   - ctx: active context; z: read-only already standardized chronological observations.
//   - valid: optional matching mask; allowance >= 0 and threshold > 0, both finite.
//
// Returns:
//   - *Result: alarms and final state with identity Options, or nil on error.
//
// Errors:
//   - Same categories and precedence as Analyze with Center=0 and Scale=1.
//
// Determinism:
//   - Exact projection of the explicit identity-configuration Analyze call.
//
// Complexity:
//   - Time O(n), Space O(e+1).
//
// Notes:
//   - The caller owns the transformation and its training-period provenance.
//
// AI-Hints:
//   - Do not use this shortcut on physical-unit values or normalize held-out data anew.
func AnalyzeStandardized(ctx context.Context, z []float64, valid []bool, allowance, threshold float64) (*Result, error) {
	return Analyze(ctx, z, valid, Options{Scale: 1, Allowance: allowance, Threshold: threshold}) // Explicit identity, no alternate kernel.
}

// analyze admits a fresh chronological scan and returns a value artifact internally.
// Both public batch facades share this boundary to preserve precedence and avoid pointer allocation.
// Complexity: O(n) time, O(e+1) space; errors always discard the private result.
func analyze(ctx context.Context, x []float64, valid []bool, opts Options) (Result, error) {
	if err := validateContext(ctx); err != nil {
		return Result{}, err // Context admission precedes all option and shape checks.
	}
	o, err := validateOptions(opts) // Freeze canonical options before examining the mask.
	if err != nil {
		return Result{}, err
	}
	if err = validateShape(x, valid); err != nil {
		return Result{}, err // Reject mismatched masks before accessing any row.
	}
	return detect(ctx, x, valid, Stream{state: State{Version: stateVersion, Options: o}}) // Scan a private zero-origin state.
}

// Push admits one observation at the next absolute index, transactionally.
// A valid observation updates both rounded accumulators; a masked row resets both.
//
// Implementation:
//   - Stage 1: Reject a nil or unconfigured receiver.
//   - Stage 2: Delegate index, mask, numeric admission, and recurrence to step.
//   - Stage 3: Return the event after the successful state commit, or a zero event on failure.
//
// Behavior highlights:
//   - A false mask ignores every payload bit, including NaN and infinity.
//   - A failed call does not consume its index; a successful gap does.
//
// Inputs:
//   - x: observation in Center/Scale units; valid: whether x is admitted to arithmetic.
//
// Returns:
//   - Event and true on crossing; Event{} and false on silence or error.
//
// Errors:
//   - ErrInput: nil/unconfigured receiver; ErrRange: exhausted index or rounded overflow.
//   - ErrValue: admitted non-finite x. Row-specific numeric errors carry the absolute index.
//
// Determinism:
//   - Exact binary64 stages; Up before Down; reset both accumulators on any crossing.
//
// Complexity:
//   - Time O(1), Space O(1), bounded by binary64 width; successful calls allocate no heap.
//
// Notes:
//   - The owner serializes every access; error atomicity does not provide synchronization.
//
// AI-Hints:
//   - Retry corrected data at the same index; never saturate overflowing positive scores.
func (s *Stream) Push(x float64, valid bool) (Event, bool, error) {
	if !s.ready() {
		return Event{}, false, ErrInput // No access to unconfigured state.
	}
	return s.step(x, valid) // One transition for online and batch ingestion.
}

// PushBatch admits a chronological chunk starting at the stream's current absolute index.
// It commits the whole chunk or none of it, so a failed chunk may be retried unchanged.
//
// Implementation:
//   - Stage 1: Admit context, receiver, and mask shape before accessing rows.
//   - Stage 2: Scan a private value copy of the stream using the canonical kernel.
//   - Stage 3: After the final context check, commit Final and publish the detached result.
//
// Behavior highlights:
//   - Event.Index remains absolute; gaps occupy slots and reset both accumulators.
//   - An empty chunk succeeds without changing the state, even at an exhausted index.
//
// Inputs:
//   - ctx: active non-nil context; x: read-only next chronological chunk.
//   - valid: nil or same-length mask; the stream's frozen Options are reused.
//
// Returns:
//   - *Result: events only from this chunk and its final state; nil on error.
//
// Errors:
//   - ErrInput, ctx.Err(), ErrShape: context/receiver/shape admission in that order.
//   - ErrValue, ErrRange: failing row (absolute index), or output capacity exhaustion.
//   - ctx.Err(): cancellation during scan or before commit; receiver unchanged on every error.
//
// Determinism:
//   - On success equivalent to calling Push on each row in order from the same state.
//
// Complexity:
//   - Time O(n), Space O(e+1); no input copies or full observation history.
//
// Notes:
//   - The owner must serialize access to the stream and separately coordinate durable side effects.
//
// AI-Hints:
//   - Do not implement chunk rollback by publishing events before the entire scan succeeds.
func (s *Stream) PushBatch(ctx context.Context, x []float64, valid []bool) (*Result, error) {
	if err := validateContext(ctx); err != nil {
		return nil, err // Match fresh batch context precedence.
	}
	if !s.ready() {
		return nil, ErrInput // A nil or zero stream has no continuation to copy.
	}
	if err := validateShape(x, valid); err != nil {
		return nil, err // Do not touch the stream on malformed chunks.
	}
	result, err := detect(ctx, x, valid, *s) // Value copy isolates all intermediate mutations.
	if err != nil {
		return nil, err // Both pending events and candidate state are discarded.
	}
	s.state = result.Final // Single successful commit after cancellation check.
	return &result, nil    // Events and state are detached from the receiver.
}

// Snapshot returns the committed continuation record by value.
// No caller mutation of that record affects the stream.
//
// Implementation:
//   - Stage 1: Check receiver readiness without dereferencing nil.
//   - Stage 2: Copy the committed state, or return the zero State.
//
// Behavior highlights:
//   - No allocation, aliasing, history reconstruction or arithmetic.
//
// Returns:
//   - State: detached version-1 record; zero State for nil/unconfigured receiver.
//
// Determinism:
//   - Preserves committed binary64 bits and the exact next index.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Serialize with mutation; the zero record is not restorable. No errors are returned.
//
// AI-Hints:
//   - Serialize floats losslessly and attach source/model identity in the outer envelope.
func (s *Stream) Snapshot() State {
	if !s.ready() {
		return State{} // Explicit nil/zero receiver policy.
	}
	return s.state // All fields are values, so a simple copy is detached.
}

// Restore replaces the committed state with a compatible version-1 snapshot.
// Failed validation leaves every bit of the receiver's state unchanged.
//
// Implementation:
//   - Stage 1: Reject nil or unconfigured receiver.
//   - Stage 2: Validate version, options, index and accumulators; canonicalize signed zeros.
//   - Stage 3: Commit the validated local value exactly once.
//
// Behavior highlights:
//   - Both accumulators may be positive; the threshold bounds are strict.
//
// Inputs:
//   - state: detached record with matching options and valid structural bounds.
//
// Returns:
//   - error: nil on successful replacement, otherwise no state change.
//
// Errors:
//   - ErrInput: nil/unconfigured receiver; ErrState: malformed or incompatible snapshot.
//
// Determinism:
//   - Exact replay with identical future observations and admitted state.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Structural validation does not authenticate history; owner serializes mutations.
//
// AI-Hints:
//   - Validate source identity externally; never reconstruct sums from rounded event scores.
func (s *Stream) Restore(state State) error {
	if !s.ready() {
		return ErrInput // Restore cannot initialize the zero-value receiver.
	}
	candidate, err := validateState(state, s.state.Options) // Compare against frozen configuration.
	if err != nil {
		return err // No receiver field has been modified.
	}
	s.state = candidate // Publish canonical state only after all checks pass.
	return nil
}
