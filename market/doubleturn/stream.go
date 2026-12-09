// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn owns the transactional composition with the public pivot stream.
// The hot path never snapshots or clones the nested window.
package doubleturn

import (
	"errors"
	"math"

	"github.com/lvlath/go/timeseries/pivots"
)

// Stream is a configured single-owner causal detector of completed reversals.
// The nested pivot stream owns the bounded window; the outer automaton has constant size.
//
// Implementation:
//   - Stage 1: Admit a new observation and stage old-candidate evaluation in a value copy.
//   - Stage 2: Advance the nested pivot stream transactionally.
//   - Stage 3: Register any newly confirmed pivot, update the prior close and commit the outer state.
//
// Behavior highlights:
//   - A gap consumes an original index and resets both layers.
//   - No candidate or price-history array grows with MaxWait.
//
// Inputs:
//   - Construct using New; submit every completed observation exactly once in order.
//
// Returns:
//   - Detached crossing values and independently owned snapshots.
//
// Errors:
//   - ErrState for nil/unconfigured receiver; admission and resource errors preserve the state.
//
// Determinism:
//   - Single chronological transition per accepted observation; old crossing before new geometry.
//
// Complexity:
//   - Push Time O(1) amortized, O(W) worst case in nested pruning/growth; Space O(min(W,n)) plus O(1) outer state.
//
// Notes:
//   - No locks; do not copy a configured Stream or concurrently call its methods.
//   - Error atomicity is not concurrency synchronization.
//
// Nilability:
//   - Nil or zero Stream rejects Push and Restore; Snapshot returns zero State.
//
// AI-Hints:
//   - Never call Snapshot inside Push; this would turn the nested window copy into per-bar work.
type Stream struct {
	opts    Options        // Immutable admitted policy.
	pivot   *pivots.Stream // Sole owner of the nested extrema window.
	next    int64          // Mirrors PivotState.Next after every committed transition.
	machine automaton      // Fixed-size FIFO, active value and previous close.
}

// Push consumes one observation and returns a confirmed crossing when one exists.
// The current observation cannot break the geometry it first confirms.
//
// Implementation:
//   - Stage 1: Admit receiver, index and unmasked positive finite price.
//   - Stage 2: Stage expiry or crossing of the old candidate in a fixed value copy.
//   - Stage 3: Advance the nested stream; discard staged outer changes on dependency failure.
//   - Stage 4: Register any new pivot, update the previous close or reset on gap, then commit.
//
// Behavior highlights:
//   - The outer successful transition does not allocate; nested rings may grow until their actual occupancy high-water mark.
//   - An invalid mask ignores even NaN/Inf and consumes an original index.
//
// Inputs:
//   - price: close of a completed bar, positive finite if valid; otherwise ignored.
//   - valid: whether the observation exists at this original grid coordinate.
//
// Returns:
//   - Event,true,nil for crossing; zero Event,false,nil for absence; zero Event,false,error on rejection.
//
// Errors:
//   - ErrState, ErrRange, ErrNonFinite, ErrPrice in admission order; nested range cause retained.
//
// Determinism:
//   - Old active candidate first, new pivot second; at most one event per accepted bar.
//
// Complexity:
//   - Time O(1) amortized, O(W) worst case in dependency; Space O(1) additional outer state.
//
// Notes:
//   - Single owner; no flush, gap compression, implicit input units or event retraction.
//
// Nilability:
//   - Nil and zero receivers return ErrState.
//
// AI-Hints:
//   - Use valid=false for a genuinely missing bar, not a replacement numeric price.
//   - Evaluating newly registered geometry against the current close breaks causality.
func (s *Stream) Push(price float64, valid bool) (Event, bool, error) {
	// Stage 1: reject unconfigured streams before dereferencing state.
	if s == nil || s.pivot == nil {
		return Event{}, false, ErrState
	}
	// The next index cannot be incremented beyond the int64 grid.
	if s.next == math.MaxInt64 {
		return Event{}, false, ErrRange
	}
	// Masked payloads have no numerical meaning and must not be inspected.
	if valid {
		if err := validatePrice(price); err != nil {
			return Event{}, false, err
		}
	}
	// Stage 2: copy only value fields. Expiry/crossing cannot mutate committed state.
	staged := s.machine
	var event Event
	var ok bool
	if valid {
		event, ok = staged.crossing(s.next, price, s.opts)
	}
	// Stage 3: pivots.Push is transactional; on error neither layer has advanced.
	p, confirmed, err := s.pivot.Push(price, valid)
	if err != nil {
		return Event{}, false, errors.Join(ErrRange, err)
	}
	// Stage 4: clear both continuity anchors on a gap, otherwise register the new pivot.
	if !valid {
		staged = automaton{}
	} else {
		if confirmed {
			staged.register(p, s.opts)
		}
		staged.prevValid, staged.prevClose = true, price
	}
	// All remaining work is infallible; commit both logical layers at one boundary.
	s.machine = staged
	s.next++ // Admission above proves representability; nested Next advances identically.
	return event, ok, nil
}

// Snapshot returns a detached versioned checkpoint after the last committed observation.
// It preserves the logical nested suffix, chronological FIFO and active value independently.
//
// Implementation:
//   - Stage 1: Request the public dependency snapshot of the logical tail.
//   - Stage 2: Copy only live recent events and detach the optional active candidate.
//   - Stage 3: Return the outer version, policy, previous-close flag and copied continuation.
//
// Behavior highlights:
//   - No mutable aliases to the receiver; no historical output ledger.
//
// Inputs:
//   - s: configured single-owner stream, or nil/unconfigured receiver.
//
// Returns:
//   - Independent State; zero State for an unconfigured stream.
//
// Determinism:
//   - Recent and Tail preserve original chronological order; no event is emitted.
//
// Complexity:
//   - Time O(1+len(Tail)), Space O(1+len(Tail)), bounded by O(W).
//
// Notes:
//   - May allocate; take checkpoints at durability boundaries rather than on every bar.
//
// Nilability:
//   - Nil receiver is safe and returns zero State.
//
// AI-Hints:
//   - Store event publication offsets together with the checkpoint outside the detector.
func (s *Stream) Snapshot() State {
	if s == nil || s.pivot == nil {
		return State{}
	}
	// Copy the bounded outer values and ask pivots for its detached logical tail.
	a := s.machine
	state := State{
		Version: stateVersion, Options: s.opts, PivotState: s.pivot.Snapshot(),
		PrevValid: a.prevValid, PrevClose: a.prevClose, Recent: make([]pivots.Event, a.count),
	}
	copy(state.Recent, a.recent[:a.count]) // No unused FIFO slots or retained aliases.
	if a.active.Kind != 0 {
		c := a.active // A detached candidate value, not a pointer into the stream.
		state.Active = &c
	}
	return state
}

// Restore replaces the stream with a compatible detached continuation.
// All admission and dependency replay succeed before any receiver field is replaced.
//
// Implementation:
//   - Stage 1: Validate receiver, option identity and outer/nested visible evidence.
//   - Stage 2: Construct a fresh nested stream and delegate its version and replay admission.
//   - Stage 3: Copy bounded outer state from the checkpoint and commit the complete replacement.
//
// Behavior highlights:
//   - A failed restoration does not change current prices, counters, FIFO or active candidate.
//   - No historical event is emitted; input slices and pointer are never retained.
//
// Inputs:
//   - state: version-1 outer state with matching Options; do not concurrently mutate its fields.
//
// Returns:
//   - Nil on success; subsequent accepted observations continue at PivotState.Next.
//
// Errors:
//   - ErrState for incompatible state; nested ErrState or ErrRange is retained if returned by the dependency.
//
// Determinism:
//   - Replays retained tail in original order and preserves every stored event value.
//
// Complexity:
//   - Time O(W), Space O(W), including the temporarily coexisting old and new nested states.
//
// Notes:
//   - Structural checks cannot authenticate observations outside the retained evidence.
//
// Nilability:
//   - Nil/unconfigured receiver returns ErrState.
//
// AI-Hints:
//   - Restore only into a stream with the same explicit option values.
//   - Do not use checkpoint editing to reconcile revised market history.
func (s *Stream) Restore(state State) error {
	if s == nil || s.pivot == nil {
		return ErrState
	}
	// Stage 1: check outer structure before allocating replacement storage.
	if err := validateState(state, s.opts); err != nil {
		return err
	}
	// Stage 2: isolate the nested replay; failure leaves the original stream untouched.
	fresh, err := New(s.opts)
	if err != nil {
		return errors.Join(ErrState, err)
	}
	if err = fresh.pivot.Restore(state.PivotState); err != nil {
		return errors.Join(ErrState, err)
	}
	// Stage 3: reconstruct the fixed outer state only after nested admission succeeds.
	fresh.next = state.PivotState.Next
	fresh.machine.count = copy(fresh.machine.recent[:], state.Recent)
	fresh.machine.prevValid, fresh.machine.prevClose = state.PrevValid, state.PrevClose
	if state.Active != nil {
		fresh.machine.active = *state.Active
	}
	*s = *fresh // Publish the complete replacement; no borrowed snapshot references.
	return nil
}
