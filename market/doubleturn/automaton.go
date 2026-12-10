// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn owns the bounded outer transition.
// Old-candidate publication is independent of new-pivot registration.
package doubleturn

import "github.com/lvlath/go/timeseries/pivots"

// automaton owns the bounded outer reversal state independently of the nested pivot window.
// Its fixed value representation permits transactional staging without copying the dependency rings.
//
// Implementation:
//   - Stage 1: Keep each confirmed pivot in a three-slot FIFO, regardless of kind.
//   - Stage 2: Hold at most one qualifying active candidate and the adjacent valid close.
//   - Stage 3: Clear all outer fields on a gap; stage changes by copying the value.
//
// Behavior highlights:
//   - No pointers to mutable price history and no MaxWait-sized storage.
//
// Determinism:
//   - All transitions depend only on chronological accepted observations.
//
// Complexity:
//   - Space O(1); copy Time O(1).
//
// Notes:
//   - The count bounds the number of initialized FIFO slots; zero kind is the absent candidate.
//
// AI-Hints:
//   - Do not turn active into a growing collection or filter same-kind pivots before registration.
type automaton struct {
	recent    [recentLimit]pivots.Event // Chronological fixed-capacity FIFO.
	count     int                       // Number of initialized slots in [0,recentLimit].
	active    Candidate                 // Kind zero means no candidate.
	prevValid bool                      // Whether the adjacent preceding close exists.
	prevClose float64                   // Positive preceding close or canonical +0 after a gap.
}

// crossing checks only an already-active candidate against the current close.
// It enforces the exact post-confirmation wait horizon and the strict neckline transition.
//
// Implementation:
//   - Stage 1: Return absence for no candidate; expire when elapsed age is greater than MaxWait.
//   - Stage 2: Require age at least one and an adjacent valid previous close.
//   - Stage 3: Compare against the neckline in the candidate direction and consume the value on success.
//
// Behavior highlights:
//   - Current equality never crosses; previous equality is allowed.
//   - Index subtraction avoids computing a potentially overflowing absolute deadline.
//
// Inputs:
//   - j: current accepted original index; price: valid positive close; o: admitted policy.
//
// Returns:
//   - Detached Event and true on crossing; zero Event and false otherwise.
//
// Determinism:
//   - Old candidate is evaluated before any new pivot from this bar is registered.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - The receiver is a staged value, not the committed outer automaton.
//   - Age>=1 and PrevValid hold for reachable active states; the guard makes the predicate explicit.
//
// AI-Hints:
//   - Never move the current strict comparison to <= or >=.
//   - Do not consume a candidate at age exactly MaxWait before testing its final eligible crossing.
func (a *automaton) crossing(j int64, price float64, o Options) (Event, bool) {
	// Take the existing value before any possible registration from this bar.
	c := a.active
	if c.Kind == 0 {
		return Event{}, false
	}
	// The current coordinate follows the candidate confirmation in a reachable stream.
	age := j - c.C.KnownAt
	if age > o.MaxWait {
		a.active = Candidate{} // Expiry consumes the candidate without publication.
		return Event{}, false
	}
	neck := c.B.Value // The middle pivot is the fixed horizontal neckline.
	if age < 1 || !a.prevValid {
		return Event{}, false
	}
	// Previous equality is legal; current equality is never a strict crossing.
	crossed := c.Kind == Top && a.prevClose >= neck && price < neck || c.Kind == Bottom && a.prevClose <= neck && price > neck
	if !crossed {
		return Event{}, false
	}
	a.active = Candidate{} // Consume exactly once before a later replacement can register.
	return Event{Candidate: c, GeometryKnownAt: c.C.KnownAt, BreakAt: j, BreakClose: price}, true
}

// register incorporates one newly confirmed pivot into the three-slot chronological FIFO.
// Only a newly qualifying triple replaces the current active candidate.
//
// Implementation:
//   - Stage 1: Fill the next unused slot or shift the full FIFO by one event.
//   - Stage 2: Evaluate geometry only when three actual events are present.
//   - Stage 3: Replace the active value on qualification; otherwise leave it unchanged.
//
// Behavior highlights:
//   - No skipping same-kind events, gap compression, or backtracking to older triples.
//
// Inputs:
//   - p: detached pivot confirmed on this bar; o: admitted options.
//
// Returns:
//   - Mutates only the staged outer automaton; no event is published here.
//
// Determinism:
//   - Arrival order defines the exact triple; the newest qualifying triple wins.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// Notes:
//   - Caller runs crossing first; the new candidate is eligible on a later bar only.
//
// AI-Hints:
//   - Do not check newly registered geometry against the close that confirmed it.
func (a *automaton) register(p pivots.Event, o Options) {
	// Every confirmed pivot enters the same FIFO, including repeated kinds.
	if a.count < recentLimit {
		a.recent[a.count] = p
		a.count++
	} else {
		a.recent[0], a.recent[1], a.recent[2] = a.recent[1], a.recent[2], p
	}
	// Warm-up retains the available pivots but cannot classify an incomplete triple.
	if a.count == recentLimit {
		x, y, z := a.recent[0], a.recent[1], a.recent[2]
		if kind := geometry(x, y, z, o); kind != 0 {
			// A qualifying newer triple wins; a rejected triple leaves the old value intact.
			a.active = Candidate{Kind: kind, A: x, B: y, C: z}
		}
	}
}
