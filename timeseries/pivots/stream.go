// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines the single-owner streaming detector and continuation boundary.
// This file owns the shared comparison transition, transactional admission and replay.
package pivots

import "math"

// Stream detects one candidate per accepted observation on a single scalar grid.
// Construct with New; the zero value is not a configured detector.
//
// Implementation:
//   - Keep the valid suffix of at most W-1 and two bounded monotone queues.
//   - On a valid observation, insert, test the candidate, then retire the oldest.
//   - A masked observation consumes an index and clears the logical window.
//
// Behavior highlights:
//   - No storage is reserved for unseen observations; rejected pushes do not mutate.
//   - No Flush, implicit reset, interpolation, or provisional extrema.
//
// Inputs:
//   - New admits positive shoulders; each Push accepts one value and validity flag.
//
// Returns:
//   - Confirmed Event values and detached State snapshots, never provisional extrema.
//
// Errors:
//   - ErrState on an unconfigured receiver; ErrRange or ErrNonFinite on rejected Push.
//
// Determinism:
//   - Original index order; strict comparisons, exact tie exclusion and gap boundaries.
//
// Complexity:
//   - O(min(W,n)) retained working storage for n accepted observations.
//   - Push O(1) amortized; individual queue pruning or growth may take O(W).
//
// Notes:
//   - One owner; no internal locks. Do not copy a configured Stream by value.
//   - Concurrent operations on the same stream are unsupported; independent
//     streams may be used concurrently. Error atomicity is not synchronization.
//
// Nilability:
//   - Push and Restore on nil/uninitialized receivers return ErrState;
//     Snapshot returns the zero State, which Restore rejects.
//
// AI-Hints:
//   - The two queues are not interchangeable with non-strict pruning: ties survive.
type Stream struct {
	opts  Options       // Frozen shoulder identity for this stream.
	width int           // Validated complete window width, zero only when unconfigured.
	next  int64         // Original index of the next observation, including gaps.
	tail  ring[float64] // At most W-1 consecutive valid values, in chronological order.
	high  monotone      // Nonincreasing maximum candidates with exact front multiplicity.
	low   monotone      // Nondecreasing minimum candidates with exact front multiplicity.
}

// prepare admits all three new capacities before committing any allocation.
// The queues may temporarily contain W elements; the tail retains W-1.
//
// Implementation:
//   - Stage 1: plan the tail capacity, capped at W-1, including one new value.
//   - Stage 2: plan both queue capacities for insertion before strict pruning.
//   - Stage 3: reserve only after every payload count is representable.
//
// Behavior highlights:
//   - Rejected planning changes neither physical capacity nor committed observations.
//
// Inputs: configured receiver with internally consistent ring lengths and capacities.
// Returns: nil with sufficient free capacity, or ErrRange before mutation.
// Determinism: growth follows actual retained counts, not hypothetical future history.
// Complexity: O(1) amortized time; O(W) worst-case growth and transient storage.
// AI-Hints: do not reserve one queue before validating the other two requests.
func (s *Stream) prepare() error {
	// Tail insertion follows retirement at full readiness, so W-1 slots suffice.
	tail, err := plannedCapacity(len(s.tail.data), min(s.tail.size+1, s.width-1), s.width-1, valueBytes)
	if err != nil {
		return err
	}
	// Both deques may temporarily contain the complete W-point window.
	high, err := plannedCapacity(len(s.high.q.data), s.high.q.size+1, s.width, pointBytes)
	if err != nil {
		return err
	}
	// Plan the minimum queue independently; its occupancy can differ from the maximum.
	low, err := plannedCapacity(len(s.low.q.data), s.low.q.size+1, s.width, pointBytes)
	if err != nil {
		return err
	}
	// All range checks succeeded. No sentinel failure is possible during these reserves.
	s.tail.reserve(tail)
	s.high.q.reserve(high)
	s.low.q.reserve(low)
	return nil
}

// accept is the single comparison kernel used by both batch and streaming execution.
// Its caller has checked the receiver, index range and finiteness for valid observations.
//
// Implementation:
//   - Stage 1: consume a masked position and retire its preceding valid run, or admit capacity.
//   - Stage 2: insert the finite observation into both queues and inspect the sole ready candidate.
//   - Stage 3: expire the oldest point of a complete window, retain the future suffix and advance Next.
//
// Behavior highlights:
//   - A gap changes readiness but never changes the original index grid.
//   - Full-window confirmation happens before expiration; the tail never exceeds W-1.
//
// Inputs: x is admitted when valid=true; valid=false ignores all bits of x.
// Returns: a confirmed Event with ok=true, zero Event with ok=false, or ErrRange.
// Errors: only storage admission can fail here, before any state change.
// Determinism: increasing Next and exact strict-extremum comparisons.
// Complexity: O(1) amortized time, O(W) worst-case; retained storage O(min(W,n)).
// AI-Hints: never evaluate i=j-Right before a full valid window is available.
func (s *Stream) accept(x float64, valid bool) (Event, bool, error) {
	if !valid {
		// A gap ends the current contiguous run, but still occupies this observation index.
		s.tail.clear()
		s.high.clear()
		s.low.clear()
		s.next++ // The caller already proved the counter has headroom.
		return Event{}, false, nil
	}
	// Complete storage admission before inserting any point or moving Next.
	if err := s.prepare(); err != nil {
		return Event{}, false, err
	}
	j := s.next // This observation is the only possible confirmation coordinate.
	p := point{index: j, value: canonicalZero(x)}
	s.high.push(p, true) // Strictly prune dominated maxima; keep ties.
	s.low.push(p, false) // Apply the dual rule to minima.
	event := Event{}     // Warm-up or an ordinary non-extremum publishes nothing.
	if s.tail.size == s.width-1 {
		// W-1 prior consecutive values plus the new point prove a complete window.
		i := j - int64(s.opts.Right) // The full window also proves this index is nonnegative.
		event = s.confirm(i, j)      // Inspect before retiring the current left boundary.
		oldest := j - int64(s.width-1)
		s.high.expire(oldest) // Remove the outgoing index only if still a candidate.
		s.low.expire(oldest)
		s.tail.popFront() // Retire the same index from the chronological suffix.
	}
	s.tail.append(p.value) // Retain the newest value for the next window or snapshot.
	s.next++               // Commit the accepted index after all non-failing updates.
	return event, event.Kind != 0, nil
}

// confirm classifies the sole candidate of the just-closed complete valid window.
// Front identity and exact multiplicity together prove strict extremality in O(1).
//
// Inputs: i=j-Right is the candidate; j is the newest accepted coordinate.
// Returns: a Peak, a Trough, or the zero Event; W>=3 excludes simultaneous kinds.
// Determinism: exact comparisons encoded in the two queues, not a heuristic peak priority.
// Complexity: Time O(1), Space O(1); no candidate lookup or arithmetic on values.
// AI-Hints: a unique front at a different index is not an event at this step.
func (s *Stream) confirm(i, j int64) Event {
	if s.high.uniqueAt(i) {
		// The candidate is the only maximum; use its stored exact value.
		return Event{Kind: Peak, Index: i, KnownAt: j, Value: s.high.q.at(0).value}
	}
	if s.low.uniqueAt(i) {
		// The dual minimum proof is independent of the maximum queue.
		return Event{Kind: Trough, Index: i, KnownAt: j, Value: s.low.q.at(0).value}
	}
	return Event{}
}

// Push consumes one observation and publishes only its newly confirmed candidate.
// A successful call advances the original time grid exactly once, including gaps.
//
// Implementation:
//   - Stage 1: validate receiver, Next and a valid observation's numeric domain.
//   - Stage 2: admit storage, update queues and test the complete window.
//   - Stage 3: retire the oldest value and commit Next, or clear on a gap.
//
// Inputs:
//   - x: scalar in caller-defined units; ignored completely if valid=false.
//   - valid: observation availability (not a truth test on x).
//
// Returns:
//   - Event, true, nil only when a strict pivot is confirmed now.
//   - Zero Event, false, nil during warm-up, gaps and non-extrema.
//   - Zero Event, false, error with all committed state unchanged on rejection.
//
// Errors:
//   - ErrState: nil or uninitialized receiver; ErrRange: Next=MaxInt64 or payload.
//   - ErrNonFinite: non-finite valid observation, after the index check.
//
// Determinism:
//   - Input order, exact float64 comparisons, no epsilon or equality tie-break.
//
// Behavior highlights:
//   - A full valid window is required after every gap; no implicit Flush exists.
//   - The last admissible observation index is MaxInt64-1, for either validity flag.
//
// Complexity:
//   - Amortized O(1) time, O(min(W,n)) retained storage; no allocation once all
//     ring capacities cover the actual occupancy. A new occupancy high can still grow
//     a queue after the first complete window.
//   - Worst-case O(W) time for growth, pruning or a new front run count.
//
// Notes:
//   - Single-owner mutation; inputs and returned Event are values, not aliases.
//
// Nilability:
//   - A nil or zero-value receiver returns ErrState without dereferencing it.
//
// AI-Hints:
//   - Never move Next on error or publish the event at Index instead of KnownAt.
//   - A missing observation must be submitted with valid=false, not omitted.
func (s *Stream) Push(x float64, valid bool) (Event, bool, error) {
	// Stage 1: receiver admission precedes all numeric and resource checks.
	if s == nil || s.width == 0 {
		return Event{}, false, ErrState
	}
	// Advancing this counter is mandatory even for masked observations.
	if s.next == math.MaxInt64 {
		return Event{}, false, ErrRange
	}
	// Never interpret a masked numeric payload; reject valid non-finite values atomically.
	if valid && !finite(x) {
		return Event{}, false, ErrNonFinite
	}
	return s.accept(x, valid) // Stage 2 and 3: shared admission, transition and publication.
}

// Snapshot copies the exact valid suffix needed for future confirmations.
// The detached v1 artifact contains no provisional event or queue internals.
//
// Implementation:
//   - Stage 1: check the configured receiver.
//   - Stage 2: allocate exactly the live suffix length and copy in chronological order.
//   - Stage 3: publish version, frozen options, Next and caller-owned Tail.
//
// Behavior highlights:
//   - Masked gaps leave no pre-gap values; the latest W-1 valid observations suffice.
//
// Inputs:
//   - s: single-owner receiver, which may be nil or unconfigured.
//
// Returns:
//   - Version=1, Options, Next and a non-nil chronological Tail on configured streams.
//   - Zero State on a nil/uninitialized receiver; not a restorable state.
//
// Errors:
//   - No returned error; an unconfigured receiver yields the zero State.
//
// Determinism:
//   - Logical chronological order, independent of internal capacities and head positions.
//
// Complexity:
//   - Time and space O(1+len(Tail)), bounded by O(W).
//
// Notes:
//   - Same-owner operation; mutating the returned slice cannot affect the stream.
//
// AI-Hints:
//   - Do not include the retired Wth value or any observation before the last gap.
func (s *Stream) Snapshot() State {
	if s == nil || s.width == 0 {
		return State{} // Invalid version zero distinguishes absence of configured state.
	}
	tail := make([]float64, s.tail.size) // Exact live length, including a non-nil empty tail.
	for i := range tail {
		tail[i] = s.tail.at(i) // Copy logical, not physical, order after wraparound.
	}
	return State{Version: stateVersion, Options: s.opts, Next: s.next, Tail: tail}
}

// Restore replaces a configured stream with a validated, independently owned state.
// The comparison queues are rebuilt in original index order; no event is emitted.
//
// Implementation:
//   - Stage 1: validate version, options, index, suffix length and finite values.
//   - Stage 2: replay the suffix in a fresh stream at Next-len(Tail).
//   - Stage 3: replace the receiver only after complete success.
//
// Behavior highlights:
//   - No historical event can be emitted by replaying at most W-1 observations.
//   - An exhausted Next is restorable but cannot accept another observation.
//
// Inputs:
//   - state: v1 snapshot, not concurrently mutated during the call.
//
// Returns:
//   - nil after committing a detached continuation; errors leave the receiver intact.
//
// Errors:
//   - ErrState: nil/uninitialized receiver or invalid snapshot.
//   - ErrRange: unrepresentable storage during replay.
//
// Determinism:
//   - Replay is chronological and exact; negative zero is canonicalized.
//
// Complexity:
//   - O(len(Tail)) time and new storage; existing receiver storage coexists until
//     commit, so peak working storage is O(W) across old and new states.
//
// Notes:
//   - Single-owner replacement; the supplied Tail is not retained or modified.
//
// Nilability:
//   - A nil or zero-value receiver returns ErrState; construct with New first.
//
// AI-Hints:
//   - Do not equate structurally admissible snapshots with authenticated history.
//   - Replay at the original absolute indices, never at zero unless the tail began there.
func (s *Stream) Restore(state State) error {
	// Stage 1: validate everything before allocating or replacing the receiver.
	if s == nil || s.width == 0 {
		return ErrState
	}
	if err := validateState(state, s.opts, s.width); err != nil {
		return err
	}
	// Stage 2: length<=Next proves the subtraction is safe; len(Tail)<W prevents emission.
	fresh := Stream{opts: s.opts, width: s.width, next: state.Next - int64(len(state.Tail))}
	for _, x := range state.Tail {
		// The entire tail is finite and valid. Replay rebuilds queues in absolute index order.
		if _, _, err := fresh.accept(x, true); err != nil {
			return err // Only fresh state was changed; the receiver is still intact.
		}
	}
	// Stage 3: commit the independent state only after every transition succeeded.
	*s = fresh
	return nil
}
