// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage defines sampled competing-event contracts.
// This file owns value carriers, stable outcome codes and nil-safe result projections.
package firstpassage

// Window defines one predetermined risk interval and knowledge snapshot.
// All coordinates share one signed integer unit; zero and negative times are ordinary values.
// Implementation:
//   - Validate endpoint order, positive spacing, knowledge cutoff and exact lattice divisibility.
//   - Use the fixed grid for both admission and witness selection.
//
// Behavior highlights: End is inclusive; AsOf can precede or follow End.
// Inputs: Origin<End, Step>0, AsOf>=Origin, and (End-Origin) divisible by Step mathematically.
// Returns: a reference-free configuration copied by value; not a mutable calendar.
// Errors: Evaluate returns ErrWindow if any window invariant fails.
// Determinism: coordinates are interpreted literally; no inferred calendar or rounding.
// Complexity: Time O(1) admission, Space O(1) including the cached lattice.
// Notes: the zero Window is invalid; no defaults or system clocks are used.
// AI-Hints: precommit End before seeing the trajectory; do not shorten it after an early event.
type Window struct {
	// Origin is the confirmed unresolved starting point in the common signed time unit.
	// It is excluded from observations and establishes the empty-prefix availability.
	Origin int64

	// End is the inclusive final grid tick in that same unit.
	// Events at End take precedence over Timeout; End may equal MaxInt64.
	End int64

	// Step is the strictly positive spacing between consecutive expected observations.
	// It divides the exact mathematical distance End-Origin, even across signed zero.
	Step int64

	// AsOf is the inclusive knowledge cutoff for the supplied source revision.
	// It is at least Origin; later arrival times are errors, not implicitly filtered rows.
	AsOf int64
}

// Observation carries two jointly evaluable predicates and their availability.
// A missing row is distinct from a present row asserting a finalized observation loss.
// Implementation:
//   - Admit the original coordinate, order, availability and joint observation mask.
//   - Consume the row only if it is the next expected tick of the necessary prefix.
//
// Behavior highlights: KnownAt can be nonmonotone; both predicates may be true together.
// Inputs: Origin<At<=End on the admitted lattice, At<=KnownAt<=AsOf, and false predicates
// when Valid=false. An upstream adapter establishes units and the provenance of each assertion.
// Returns: reference-free evidence; Evaluate borrows the containing slice read-only.
// Errors: ErrGrid, ErrOrder, ErrTime, ErrMask in that priority at each supplied row.
// Determinism: no sorting, deduplication, resampling or inferred order within an interval.
// Complexity: Time O(1) per admitted row, Space O(1) per value.
// Notes: the zero Observation is not automatically an admissible row; validity depends on Window.
// AI-Hints: a missing predicate is not a false predicate; do not set Valid when only one can be known.
type Observation struct {
	// At is the sampled event coordinate, strictly increasing across supplied rows.
	// It must be on (Origin, End] and exactly aligned to Step; duplicate ticks are errors.
	At int64

	// KnownAt is when the complete row or final-loss assertion first became available.
	// It lies in [At, AsOf]; its order need not agree with chronological At.
	KnownAt int64

	// Valid confirms that both predicates are evaluable for the same tick or interval.
	// False explicitly asserts a finalized loss in this revision and requires both flags false.
	Valid bool

	// Target asserts the caller-defined target event at this jointly observed coordinate.
	// It can coexist with Stop; it does not identify an executable price or a financial gain.
	Target bool

	// Stop asserts the competing event under the same source and predicate policy.
	// It may coexist with Target; no within-tick order is implied by either flag.
	Stop bool
}

// Outcome is a stable mutually exclusive classification code, not a bit mask.
// Codes 1 through 6 identify successful classifications; zero denotes an uncomputed result.
// Implementation: the scan resolves gap, loss, simultaneous/exclusive events and inclusive End.
// Behavior highlights: uncertainty is a successful diagnosis, not a negative binary label.
// Inputs: admitted sampled evidence for one episode.
// Returns: exactly one named outcome on success; zero on an Evaluate failure.
// Errors: structural and context errors belong to Evaluate, not Outcome values.
// Determinism: the first decisive prefix witness determines the code without stop priority.
// Complexity: Time O(1) per transition, Space O(1).
// Notes: existing numeric codes are stable; an arbitrary uint8 is not a validated Outcome.
// AI-Hints: binary scoring uses LabelValid, not the absence of TargetFirst.
type Outcome uint8

const (
	// TargetFirst identifies an exclusive target witness before any obstacle or stop.
	// It is the only valid positive binary label, and Confirmed includes its witness.
	TargetFirst Outcome = iota + 1
	// StopFirst identifies an exclusive stop witness before any obstacle or target.
	// It defines a negative target-first label; no execution or monetary loss is implied.
	StopFirst
	// Timeout identifies complete joint observation without either event through End.
	// It defines a negative label and includes the last observed tick in Confirmed.
	Timeout
	// Ambiguous identifies both predicates on the same observed tick without known order.
	// It is not a binary label, but the jointly observed witness increases Confirmed.
	Ambiguous
	// Censored identifies an explicit finalized observation loss before any decisive event.
	// Its witness contributes KnownAt but not Confirmed and cannot supply a binary label.
	Censored
	// Pending identifies the first absent grid row regardless of snapshot age.
	// Index is -1 and later rows contribute neither Confirmed nor KnownAt.
	Pending
)

const (
	// pollInterval bounds logical row work between context checks in either pass.
	// It is independent of calendar length and does not promise wall-clock latency.
	pollInterval = 256
	// missingIndex marks the absent witness in a successful Pending result.
	// It is not used to represent a failed call, which returns exactly Result{}.
	missingIndex = -1
)

// Result is the detached evidence artifact for one episode.
// It identifies the decisive or first missing tick, the proof availability and the binary mask.
// Implementation:
//   - Validate the whole source, scan its necessary prefix, then poll before publication.
//   - Publish the witness index and count without retaining input storage or mutable state.
//
// Behavior highlights: uncertainty retains evidence; every error returns Result{}.
// Inputs: an admitted Window and its read-only source observations supplied to Evaluate.
// Returns: reference-free caller-owned values; no partially computed success on error.
// Errors: inspect the error from Evaluate before interpreting any result fields.
// Determinism: Index is the original slice index, not the theoretical calendar ordinal.
// Complexity: Time O(1) to copy or project, Space O(1) independent of input length.
// Notes: zero Result has Outcome=0 and is not a successful outcome. IsNil checks pointer identity;
// a non-nil zero Result is not a valid label. BinaryLabel projects the mask without losing KnownAt.
// AI-Hints: read TargetWon only when LabelValid is true; timeout is not financial loss.
type Result struct {
	// Outcome identifies the first decisive classification or zero on failure.
	// Successful uncertainty and structural failure are different protocol states.
	Outcome Outcome

	// Index locates the decisive present row in the original input slice.
	// Pending uses -1 because its expected tick has no supplied row.
	Index int

	// At is the decisive grid coordinate, or the first missing tick for Pending.
	// It can be zero or negative; it is not the time the result became knowable.
	At int64

	// KnownAt is the maximum availability of all necessary evidence, starting at Origin.
	// For Pending it covers only the confirmed prefix, not the diagnosis time AsOf.
	KnownAt int64

	// Confirmed counts the contiguous valid prefix, including an ambiguous witness.
	// It excludes a lost or absent tick and all rows after the first decisive place.
	Confirmed uint64

	// LabelValid admits only TargetFirst, StopFirst and Timeout to binary scoring.
	// A false mask excludes the payload, but the uncertainty reason must be retained.
	LabelValid bool

	// TargetWon is true only for the defined positive TargetFirst label.
	// Ignore it under a false LabelValid; a false payload alone is not evidence of a loss.
	TargetWon bool
}

// IsNil reports whether the result receiver is a nil pointer.
// It implements structural nilability independently of outcome or label validity.
// Implementation: compare the receiver pointer to nil without dereferencing it.
// Behavior highlights: a typed-nil *Result inside a non-nil interface is recognized.
// Inputs: r, a possibly nil *Result receiver.
// Returns: true exactly when r==nil; false for every non-nil pointer.
// Errors: none; nil receivers are supported.
// Determinism: pure pointer identity, independent of the fields.
// Complexity: Time O(1), Space O(1), no allocations.
// Notes: &Result{} and a successful Pending result are both non-nil.
// AI-Hints: check error and LabelValid separately; IsNil is not a validity predicate.
func (r *Result) IsNil() bool {
	// Avoid reading fields on a typed-nil receiver.
	return r == nil
}

// Assert structural compatibility with core.Nilable without importing graph packages.
var _ interface{ IsNil() bool } = (*Result)(nil)

// BinaryLabel projects the binary target and its earliest proof availability together.
// It prevents uncertainty from becoming a negative label or diagnostic time from becoming LabelAt.
// Implementation:
//   - Stage 1: Reject a nil receiver or false LabelValid mask without reading payload fields.
//   - Stage 2: For a valid mask, return the target flag and KnownAt exactly as published.
//   - Stage 3: Leave the full result and all diagnostic fields unchanged.
//
// Behavior highlights: a valid negative label and a valid zero availability remain real values.
// Inputs: r, a possibly nil pointer to an Evaluate-produced result.
// Returns: (targetWon, knownAt, valid); unavailable projection is (false, 0, false).
// Errors: none; caller must first check the original Evaluate error.
// Determinism: pure projection of the mask and associated scalar fields.
// Complexity: Time O(1), Space O(1); no allocation or retention.
// Notes: this is not a validator for caller-fabricated or subsequently mutated Result values.
// The full Result retains Pending/Censored/Ambiguous, witness coordinate and evidence count.
// AI-Hints: pass knownAt to a temporal admission gate only when valid; retain Outcome separately.
func (r *Result) BinaryLabel() (targetWon bool, knownAt int64, valid bool) {
	// Never expose a masked payload or interpret a nil receiver as an observed loss.
	if r.IsNil() || !r.LabelValid {
		return false, 0, false
	}
	// Keep the label and its proof availability inseparable at the consumer boundary.
	return r.TargetWon, r.KnownAt, true
}
