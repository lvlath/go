// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

// Window defines one predetermined risk interval and knowledge snapshot.
// All coordinates share one signed integer unit; zero is an ordinary time.
// The zero Window is invalid. Evaluate validates it in O(1) time and space.
type Window struct {
	// Origin is the confirmed unresolved starting point; it is excluded from observations.
	Origin int64
	// End is the inclusive final grid tick; events there precede timeout.
	End int64
	// Step is the positive grid spacing, exactly dividing the full unsigned distance.
	Step int64
	// AsOf is the inclusive knowledge cutoff, at least Origin and possibly after End.
	AsOf int64
}

// Observation carries two jointly evaluable predicates and their availability.
// A missing row differs from a present row asserting final loss. No references are retained.
type Observation struct {
	// At is the original grid coordinate, strictly increasing across rows.
	At int64
	// KnownAt is when the complete row became known, between At and AsOf inclusive.
	KnownAt int64
	// Valid confirms that both predicates are evaluable; false asserts final loss for this revision.
	Valid bool
	// Target asserts the target predicate only when Valid is true.
	Target bool
	// Stop asserts the competing stop predicate only when Valid is true.
	Stop bool
}

// Outcome is a stable classification code, not a bit mask.
// Zero is reserved for failed or uncomputed results.
type Outcome uint8

const (
	// TargetFirst identifies an exclusive target witness before any obstacle.
	TargetFirst Outcome = iota + 1
	// StopFirst identifies an exclusive stop witness before any obstacle.
	StopFirst
	// Timeout identifies complete observation without either event through End.
	Timeout
	// Ambiguous identifies both predicates on the same tick without known order.
	Ambiguous
	// Censored identifies explicit final loss before any decisive event.
	Censored
	// Pending identifies the first absent grid row regardless of snapshot age.
	Pending
)

const (
	pollInterval = 256
	missingIndex = -1
)

// Result is the detached evidence artifact for one episode.
// Error returns are Result{}; on success Outcome identifies the applicable evidence.
// Index is an original slice coordinate, not a theoretical grid ordinal.
// Complexity: O(1) storage; no retained references or mutable internal state.
// AI-Hints: read TargetWon only when LabelValid is true; timeout is not financial loss.
type Result struct {
	// Outcome identifies the first decisive state, or zero on failure.
	Outcome Outcome
	// Index locates the witness in the original slice; Pending uses -1.
	Index int
	// At is the witness coordinate or the first missing tick for Pending.
	At int64
	// KnownAt is the maximum availability of necessary evidence, including Origin.
	KnownAt int64
	// Confirmed counts the contiguous valid prefix, including an ambiguous witness but not loss.
	Confirmed uint64
	// LabelValid admits only TargetFirst, StopFirst and Timeout to binary scoring.
	LabelValid bool
	// TargetWon is true only for TargetFirst; ignore it when LabelValid is false.
	TargetWon bool
}
