// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn centralizes numeric admission and continuation invariants.
// Validation never mutates the owning stream or reads a masked numeric payload.
package doubleturn

import (
	"context"
	"math"

	"github.com/lvlath/go/timeseries/pivots"
)

// stateVersion identifies the outer continuation format independently of the dependency.
const stateVersion uint16 = 1

const (
	// recentLimit is the exact size of a consecutive geometric triple.
	recentLimit = 3
	// pollInterval bounds cancellation polling in observation and event scans.
	pollInterval = 256
	// Conservative portable event payload bound: candidate (104), indices (16), close (8).
	eventBytes = 128
)

// finite identifies the finite binary64 numeric domain.
// It distinguishes non-finite admission errors before any price-domain comparison.
//
// Behavior highlights:
//   - Both infinity signs and NaN are rejected; signed zero is finite.
//
// Inputs:
//   - v: arbitrary binary64.
//
// Returns:
//   - True exactly for a finite value.
//
// Determinism:
//   - Pure classification; independent of price sign and magnitude.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Strict positivity belongs to validatePrice, not this predicate.
//
// AI-Hints:
//   - Do not rely on v<=0 to reject NaN.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// validateOptions admits the outer interval, horizon and ratio policy.
// The dependency constructor separately owns pivot shoulder validation.
//
// Implementation:
//   - Stage 1: Reject invalid separation intervals and nonpositive wait.
//   - Stage 2: Admit a finite tolerance in [0,1).
//   - Stage 3: Admit a finite depth in (0,1).
//
// Behavior highlights:
//   - No silent defaults, epsilon or fallback option values.
//
// Inputs:
//   - o: value configuration.
//
// Returns:
//   - Nil when all outer constraints hold.
//
// Errors:
//   - ErrOption on any invalid outer field.
//
// Determinism:
//   - Interval checks precede tolerance and then depth; all have the same sentinel.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - pivots.New separately checks positive shoulders and representable full width.
//
// AI-Hints:
//   - Do not accept NaN via an ordered comparison alone.
func validateOptions(o Options) error {
	// A three-event geometry requires at least two distinct index increments.
	if o.MinSeparation < 2 || o.MaxSeparation < o.MinSeparation || o.MaxWait < 1 {
		return ErrOption
	}
	// Admit the exact symmetry fraction before any geometric computation.
	if !finite(o.Tolerance) || o.Tolerance < 0 || o.Tolerance >= 1 {
		return ErrOption
	}
	// A strictly positive depth enforces a non-flat neckline orientation.
	if !finite(o.MinDepth) || o.MinDepth <= 0 || o.MinDepth >= 1 {
		return ErrOption
	}
	return nil
}

// validatePrice admits a single unmasked close in the positive price domain.
// The non-finite class precedes the finite price-domain class.
//
// Implementation:
//   - Stage 1: Classify NaN and either infinity.
//   - Stage 2: Reject finite zero of either sign and negative values.
//
// Behavior highlights:
//   - Positive subnormals and MaxFloat64 are admitted unchanged.
//
// Inputs:
//   - v: observed valid close.
//
// Returns:
//   - Nil for a positive finite price.
//
// Errors:
//   - ErrNonFinite for NaN/Inf; ErrPrice for finite v<=0.
//
// Determinism:
//   - No rounding, clipping or normalization.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Masked payloads bypass this function.
//
// AI-Hints:
//   - Do not conflate an absent observation with a numeric zero.
func validatePrice(v float64) error {
	if !finite(v) {
		return ErrNonFinite
	}
	if v <= 0 {
		return ErrPrice
	}
	return nil
}

// validateHistory admits the whole valid numeric domain before batch computation.
// Non-finite observations globally precede finite nonpositive observations.
//
// Implementation:
//   - Stage 1: Poll cancellation while traversing original indices.
//   - Stage 2: Ignore masked payloads; return the non-finite error immediately, while remembering finite price errors.
//   - Stage 3: Perform a final cancellation check, then publish any remembered price error.
//
// Behavior highlights:
//   - A late NaN takes precedence over an earlier finite negative price.
//   - Empty, warm-up and impossible histories still obey admission.
//
// Inputs:
//   - ctx: admitted context; closes: read-only values; valid: nil or exact-length mask.
//
// Returns:
//   - Nil for fully admitted valid data.
//
// Errors:
//   - ctx.Err() at polling boundaries; ErrNonFinite before ErrPrice.
//
// Determinism:
//   - Original scan order and fixed numeric precedence.
//
// Complexity:
//   - Time O(n), Space O(1).
//
// Notes:
//   - The caller has already checked exact mask shape.
//
// AI-Hints:
//   - Do not replace this pass with first-row price validation; it changes global error precedence.
func validateHistory(ctx context.Context, closes []float64, valid []bool) error {
	// Defer the finite-price error so a later non-finite input can take precedence.
	badPrice := false
	for i, v := range closes {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// A gap has an index but no admitted numeric payload.
		if valid != nil && !valid[i] {
			continue
		}
		if !finite(v) {
			return ErrNonFinite
		}
		if v <= 0 {
			badPrice = true // Keep scanning for the higher-priority numeric class.
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if badPrice {
		return ErrPrice
	}
	return nil
}

// validPivot checks one historical pivot record against the admitted index and price domain.
// It verifies the confirmation lag without adding to an untrusted index.
//
// Implementation:
//   - Stage 1: Check the enum and strictly positive finite value.
//   - Stage 2: Require the physical index to admit a full left shoulder and KnownAt to follow it.
//   - Stage 3: Require KnownAt < Next and exact right-shoulder elapsed lag.
//
// Behavior highlights:
//   - Index and confirmation subtraction are safe because the ordering guards run first.
//
// Inputs:
//   - p: historical pivot; o: admitted options; next: nonnegative next coordinate.
//
// Returns:
//   - True when the record satisfies individual structural admission.
//
// Determinism:
//   - Exact chronological and numeric comparisons.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Visible window evidence and pair compatibility are checked separately.
//
// AI-Hints:
//   - Never compute p.Index+Right before proving that the sum is representable.
func validPivot(p pivots.Event, o Options, next int64) bool {
	return (p.Kind == pivots.Peak || p.Kind == pivots.Trough) &&
		finite(p.Value) && p.Value > 0 && p.Index >= int64(o.Pivots.Left) &&
		p.KnownAt > p.Index && p.KnownAt < next && p.KnownAt-p.Index == int64(o.Pivots.Right)
}

// visiblePivot checks the portion of a historical pivot window still retained in the nested suffix.
// It rejects contradictory evidence but does not assert authenticity for discarded observations.
//
// Implementation:
//   - Stage 1: Derive the retained suffix start and the pivot window left boundary.
//   - Stage 2: Inspect the intersection in chronological order; require exact equality at the pivot center.
//   - Stage 3: Require strict extremality for every visible neighbor.
//
// Behavior highlights:
//   - A completely discarded window has no visible values to contradict.
//
// Inputs:
//   - p: individually admitted pivot; state: already admitted nested length and price domain.
//
// Returns:
//   - False on a contradictory center or neighbor; true otherwise.
//
// Determinism:
//   - Original ascending indices, exact value comparisons.
//
// Complexity:
//   - Time O(W) worst case, Space O(1).
//
// Notes:
//   - The admitted Next and Tail bounds guarantee safe subscripts.
//
// AI-Hints:
//   - Do not demand unavailable prices or infer a missing history from the retained tail.
func visiblePivot(p pivots.Event, state State) bool {
	// The tail contains exactly [Next-len(Tail), Next).
	start := state.PivotState.Next - int64(len(state.PivotState.Tail))
	left := p.Index - int64(state.Options.Pivots.Left) // Admitted nonnegative boundary.
	for j := max(start, left); j <= p.KnownAt; j++ {
		v := state.PivotState.Tail[j-start] // KnownAt<Next ensures the upper bound.
		// The pivot center must match its record; every other visible price is a neighbor.
		if j == p.Index {
			if v != p.Value {
				return false
			}
			continue
		}
		if !strictExtreme(p, v) {
			return false
		}
	}
	return true
}

// validSequence verifies a bounded historical sequence and the evidence available for its pivots.
// Individually valid records must also agree with the strict windows of every retained pair.
//
// Implementation:
//   - Stage 1: Admit each pivot and its visible suffix evidence.
//   - Stage 2: Check the current record against every earlier record using consistentPair.
//
// Behavior highlights:
//   - A sequence may contain adjacent same-kind events only when their strict windows permit it.
//
// Inputs:
//   - seq: at most three records in candidate or recent order; state: admitted suffix.
//
// Returns:
//   - True when all visible and pairwise invariants hold.
//
// Determinism:
//   - Ascending sequence iteration; no sorting or normalization of caller state.
//
// Complexity:
//   - Time O(W), Space O(1) because there are at most three records.
//
// Notes:
//   - Passing these checks is structural compatibility, not full historical replay.
//
// AI-Hints:
//   - Never reorder or discard supplied records to make a damaged checkpoint fit.
func validSequence(seq []pivots.Event, state State) bool {
	for i, p := range seq {
		if !validPivot(p, state.Options, state.PivotState.Next) || !visiblePivot(p, state) {
			return false
		}
		// Every retained pair must agree with both strict windows where they overlap.
		for _, earlier := range seq[:i] {
			if !consistentPair(earlier, p, state.Options.Pivots) {
				return false
			}
		}
	}
	return true
}

// consistentPair tests chronology and strict ordering wherever two pivot windows overlap.
// A later pivot inside an earlier right shoulder must respect the earlier extreme;
// an earlier pivot inside a later left shoulder must respect the later extreme.
//
// Implementation:
//   - Stage 1: reject non-increasing physical indices before subtraction.
//   - Stage 2: check each pivot against the other's value when its shoulder reaches that index.
//
// Behavior highlights:
//   - Two same-kind pivots are not categorically forbidden; their windows determine compatibility.
//
// Inputs:
//   - a, b: individually admitted pivots; o: admitted shoulders.
//
// Returns:
//   - False on repeated/reversed indices or contradictory price evidence.
//
// Determinism:
//   - Exact relative index and price comparisons; no interpolation.
//
// Complexity:
//   - Time O(1), Space O(1); index subtraction follows the order check.
//
// AI-Hints:
//   - Asymmetric shoulders require checking both directions separately.
func consistentPair(a, b pivots.Event, o pivots.Options) bool {
	if a.Index >= b.Index {
		return false
	}
	distance := b.Index - a.Index
	if distance <= int64(o.Right) && !strictExtreme(a, b.Value) {
		return false
	}
	return distance > int64(o.Left) || strictExtreme(b, a.Value)
}

// strictExtreme applies the already-admitted pivot's strict window inequality.
// Equality disqualifies either kind; callers exclude the pivot's own observation.
//
// Behavior highlights:
//   - Peak requires a strictly smaller neighbor; Trough requires a strictly larger one.
//
// Inputs:
//   - p: admitted pivot, value: positive finite neighboring observation.
//
// Returns:
//   - True exactly when the supplied neighbor is consistent with that pivot.
//
// Determinism:
//   - Exact ordering; ties always fail.
//
// Complexity:
//   - Time O(1), Space O(1), with no arithmetic or rounding.
//
// AI-Hints:
//   - Do not call this predicate on the pivot center, where equality is required instead.
func strictExtreme(p pivots.Event, value float64) bool {
	return p.Kind == pivots.Peak && p.Value > value || p.Kind == pivots.Trough && p.Value < value
}

// validOverlap reconciles the saved active identity with the latest three emitted pivots.
// It verifies the candidate suffix against the FIFO prefix wherever their coordinates overlap.
//
// Implementation:
//   - Stage 1: Require a complete recent FIFO and no active C after its newest pivot.
//   - Stage 2: Allow a fully older candidate whose C predates the earliest retained FIFO index.
//   - Stage 3: If C overlaps, locate it and compare the entire shared suffix/prefix by value.
//
// Behavior highlights:
//   - A missing C inside the retained interval or conflicting record is impossible.
//
// Inputs:
//   - c: admitted active triple; recent: admitted chronological FIFO.
//
// Returns:
//   - True for a consistent overlap or a completely older identity.
//
// Determinism:
//   - Compare chronological coordinates and all shared event fields exactly.
//
// Complexity:
//   - Time O(1), Space O(1), with at most three shared events.
//
// Notes:
//   - An older candidate can remain active after later nonqualifying triples; it is not required to equal Recent.
//
// AI-Hints:
//   - Do not reject every active candidate that differs from the latest triple.
//   - Do not accept an active C missing inside the FIFO interval.
func validOverlap(c Candidate, recent []pivots.Event) bool {
	// An active triple implies the FIFO has already reached its full length.
	if len(recent) != recentLimit || c.C.Index > recent[recentLimit-1].Index {
		return false
	}
	// All active pivots can legitimately predate a later nonqualifying FIFO.
	if c.C.Index < recent[0].Index {
		return true
	}
	triple := [recentLimit]pivots.Event{c.A, c.B, c.C}
	for i, p := range recent {
		if p.Index == c.C.Index {
			// Walk backward from the common C record to compare the shared suffix.
			for k := 0; k <= i; k++ {
				if recent[i-k] != triple[recentLimit-1-k] {
					return false
				}
			}
			return true
		}
	}
	return false
}

// consistentHistories checks strict-window evidence across an active triple and its newer FIFO events.
// Disjoint identities can still have overlapping windows, so their retained values must agree.
//
// Implementation:
//   - Stage 1: skip the FIFO prefix at or before active C; validOverlap already
//     reconciled those identities and validSequence checked their internal pairs.
//   - Stage 2: compare every genuinely newer FIFO event against each active pivot.
//
// Behavior highlights:
//   - Checks only available evidence; does not reconstruct discarded prices.
//
// Inputs:
//   - active: admitted three-event triple; recent: admitted FIFO with validated overlap;
//     o: admitted shoulders.
//
// Returns:
//   - False on a contradictory cross-sequence strict-window price constraint.
//
// Determinism:
//   - Fixed chronological traversal and exact ordering comparisons.
//
// Complexity:
//   - Time O(1), Space O(1); at most nine comparisons for two three-event sequences.
//
// AI-Hints:
//   - Disjoint identity ranges are not necessarily disjoint pivot windows.
func consistentHistories(active, recent []pivots.Event, o pivots.Options) bool {
	last := active[recentLimit-1].Index // The last event of the admitted active triple.
	for _, b := range recent {
		// Shared identities and their internal pairs have already been validated.
		if b.Index <= last {
			continue
		}
		// A genuinely newer observation can still lie in an older right shoulder,
		// or its own left shoulder can reach a retained active pivot.
		for _, a := range active {
			if !consistentPair(a, b, o) {
				return false
			}
		}
	}
	return true
}

// validateState checks the outer continuation and retained cross-layer evidence before replay.
// It never mutates or silently repairs the caller checkpoint.
//
// Implementation:
//   - Stage 1: Admit outer version/options, FIFO length, nested options, Next and tail bounds.
//   - Stage 2: Validate reset or valid suffix consistency, all retained prices and recent pivots.
//   - Stage 3: Validate the active candidate identity, replacement precedence, exact geometry and elapsed age.
//
// Behavior highlights:
//   - The nested version and dependency invariants remain the responsibility of pivots.Restore.
//   - A candidate at the last eligible age may remain active; a strictly older one cannot.
//
// Inputs:
//   - state: supplied detached continuation; o: already admitted receiver options.
//
// Returns:
//   - Nil on structural and mathematical compatibility.
//
// Errors:
//   - ErrState on contradiction or incompatible outer metadata.
//
// Determinism:
//   - Fixed validation order, no sorting, price editing or heuristic tolerance.
//
// Complexity:
//   - Time O(W), Space O(1); nested replay allocates only after this phase.
//
// Notes:
//   - Historical authenticity and published-event deduplication require external provenance.
//
// AI-Hints:
//   - Never force Active to be Recent: a nonqualifying later triple can leave an older candidate alive.
//   - Compute age as (Next-1)-C.KnownAt, not Next-C.KnownAt.
func validateState(state State, o Options) error {
	// Stage 1: admit structural counts before inspecting any slice element.
	ps := state.PivotState
	width := o.Pivots.Left + o.Pivots.Right + 1 // Previously admitted by pivots.New.
	if state.Version != stateVersion || state.Options != o || len(state.Recent) > recentLimit {
		return ErrState
	}
	if ps.Options != o.Pivots || ps.Next < 0 || len(ps.Tail) >= width || int64(len(ps.Tail)) > ps.Next {
		return ErrState
	}
	// Stage 2: a reset or initial state cannot retain any evidence from a valid run.
	if !state.PrevValid {
		if math.Float64bits(state.PrevClose) != 0 || len(ps.Tail) != 0 || len(state.Recent) != 0 || state.Active != nil {
			return ErrState
		}
		return nil
	}
	// A valid previous bar must be the final nested suffix observation.
	if len(ps.Tail) == 0 || state.PrevClose != ps.Tail[len(ps.Tail)-1] {
		return ErrState
	}
	// The nested pivots price domain is wider; enforce doubleturn positivity here.
	for _, v := range ps.Tail {
		if validatePrice(v) != nil {
			return ErrState
		}
	}
	// A short retained suffix is still warming up after the most recent gap.
	if len(ps.Tail) < width-1 && (len(state.Recent) != 0 || state.Active != nil) {
		return ErrState
	}
	if !validSequence(state.Recent, state) {
		return ErrState
	}
	// Stage 3: validate the independent candidate against the already admitted history.
	return validateActive(state, o)
}

// validateActive admits the optional candidate after structural history validation.
// Its own triple may predate the recent FIFO, but retained evidence must be consistent.
//
// Implementation:
//   - Stage 1: accept absence or validate the candidate's three historical pivots.
//   - Stage 2: reconcile identities, cross-window evidence and replacement precedence.
//   - Stage 3: re-evaluate exact geometry and age at the last committed coordinate.
//
// Behavior highlights:
//   - A newer qualifying triple must replace an older active candidate.
//   - A candidate at age exactly MaxWait remains structurally admissible.
//
// Inputs:
//   - state: checkpoint with admitted nested metadata and Recent; o: receiver policy.
//
// Returns:
//   - Nil on compatibility; ErrState on any contradiction.
//
// Errors:
//   - ErrState for invalid identity, retained evidence, geometry or age.
//
// Determinism:
//   - Fixed chronological checks and exact geometric comparison.
//
// Complexity:
//   - Time O(W), Space O(1); only retained window evidence may require scanning.
//
// Notes:
//   - No mutation or inference about discarded input prices.
//
// AI-Hints:
//   - Validate candidate A/B/C independently even when it differs from Recent.
func validateActive(state State, o Options) error {
	if state.Active == nil {
		return nil
	}
	c := *state.Active
	seq := [recentLimit]pivots.Event{c.A, c.B, c.C}
	if !validSequence(seq[:], state) || !validOverlap(c, state.Recent) ||
		!consistentHistories(seq[:], state.Recent, o.Pivots) {
		return ErrState
	}
	// An older active triple cannot survive a later qualifying FIFO triple.
	// validOverlap has already established that Recent contains exactly three events.
	if c.C.Index < state.Recent[2].Index && geometry(state.Recent[0], state.Recent[1], state.Recent[2], o) != 0 {
		return ErrState
	}
	// Geometry and the last committed age must both remain admissible.
	if geometry(c.A, c.B, c.C, o) != c.Kind || c.Kind == 0 || state.PivotState.Next-1-c.C.KnownAt > o.MaxWait {
		return ErrState
	}
	return nil
}
