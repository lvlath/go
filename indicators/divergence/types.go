// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence defines explicit time, matching and geometric evidence records.
// This file owns value semantics, result access and the nilability boundary.
package divergence

import "github.com/lvlath/go/timeseries/pivots"

// Point carries a confirmed extremum and its actual delivery coordinate.
// Both coordinates refer to the original observation grid; no calendar conversion is implicit.
//
// Implementation:
//   - The producer supplies a confirmed pivots.Event; the adapter attaches availability.
//   - Match validates the individual record and stream ordering before consuming it.
//   - Selected records are copied by value, with signed zero normalized to positive zero.
//
// Behavior highlights:
//   - 0 <= Pivot.Index < Pivot.KnownAt <= AvailableAt; finite negative levels are valid.
//   - Only pivots.Peak and pivots.Trough are accepted; the zero Point is invalid.
//
// Inputs:
//   - Pivot: previously confirmed extremum; AvailableAt: actual availability in original rows.
//
// Returns:
//   - A constant-size value with no reference to the detector or source observations.
//
// Errors:
//   - Match returns ErrEvent for an invalid record and ErrOrder for a valid but unordered record.
//
// Determinism:
//   - Index and confirmation increase strictly; availability may be equal across rows.
//
// Complexity:
//   - Time O(1), Space O(1) for validation and copying one point.
//
// Notes:
//   - Caller owns provenance and continuity, including the order of deliveries at equal availability.
//
// AI-Hints:
//   - Never substitute the retrospective Index or mathematical KnownAt for actual availability.
//   - Do not compress rows across gaps, or convert indices to Unix nanoseconds.
type Point struct {
	// Pivot is a detached confirmed extremum in the original row grid.
	// Its kind, coordinates and finite level are independently validated by Match.
	Pivot pivots.Event
	// AvailableAt is the first actual delivery coordinate on the same grid.
	// It must not precede Pivot.KnownAt; equal delivery coordinates are allowed.
	AvailableAt int64
}

// Options fixes explicit matching and admission policy for one session.
// The zero value is invalid; no default thresholds, spans or budgets are inferred.
//
// Implementation:
//   - Match validates all five fields before scanning either input.
//   - The kernel consumes the value policy without mutation or alternative modes.
//
// Behavior highlights:
//   - Lag and span bounds are inclusive, while both amplitude bounds are strict.
//   - Zero amplitude and lag thresholds are meaningful; zero span and budget are not.
//
// Inputs:
//   - Row distances are integer counts; amplitude thresholds use their respective series units.
//
// Returns:
//   - A value-owned policy shared by Match and its projection facades.
//
// Errors:
//   - ErrOptions for a negative lag, nonpositive span/budget or invalid threshold.
//   - ErrBudget when combined counts or output capacity exceed admitted bounds.
//
// Determinism:
//   - Identical fields define identical eligibility, comparison and resource policies.
//
// Complexity:
//   - Time O(1), Space O(1) for policy validation.
//
// Notes:
//   - Recalibrate amplitude thresholds when units change; no relative or percent mode exists.
//
// AI-Hints:
//   - MaxLag limits extremum displacement, not confirmation or ingestion delay.
//   - MaxSpan limits consecutive price anchors; it never authorizes bridging an unmatched price.
type Options struct {
	// MaxLag is the inclusive maximum backward feature distance in original rows.
	// Zero permits only equal extremum indices, not future right-hand features.
	MaxLag int64
	// MaxSpan is the positive inclusive maximum distance between price anchors.
	// Exceeding it suppresses comparison and establishes a fresh anchor.
	MaxSpan int64
	// MinPriceMove is a finite nonnegative strict threshold in price units.
	// Equality to either signed threshold suppresses an event.
	MinPriceMove float64
	// MinFeatureMove is a finite nonnegative strict threshold in feature units.
	// It is not a percent change or a threshold in price units.
	MinFeatureMove float64
	// MaxPoints is the positive combined input count limit.
	// Both streams count, including unused or unmatched records.
	MaxPoints int
}

// Kind classifies the geometry of two matched pairs, not a forecast or position.
// Zero is reserved for absence and is never emitted by successful Match.
//
// Behavior highlights:
//   - Bullish requires falling price troughs and rising feature troughs; Bearish is the peak dual.
//
// Determinism:
//   - The numeric identifiers are fixed; they are distinct from pivots.Kind semantics.
//
// Complexity:
//   - Constant-size value; classification uses O(1) time and space per pair comparison.
//
// AI-Hints:
//   - Do not interpret a Kind as a probability, executable price or trade instruction.
type Kind uint8

const (
	// Bullish denotes strictly falling price troughs and strictly rising feature troughs.
	// Both movements must exceed their own amplitude thresholds in the required directions.
	Bullish Kind = 1
	// Bearish denotes strictly rising price peaks and strictly falling feature peaks.
	// Both movements must exceed their own amplitude thresholds in the required directions.
	Bearish Kind = 2
)

// Pair contains two causally matched, detached confirmed extrema.
// Its KnownAt equals the latest delivery of both records, necessarily that of Price.
//
// Implementation:
//   - Admit the latest unused left-hand feature of the same kind at the price's availability.
//   - Copy both records and retire the selected and earlier features of that kind.
//
// Behavior highlights:
//   - 0 <= Price.Pivot.Index-Feature.Pivot.Index <= MaxLag.
//   - Feature.AvailableAt <= Price.AvailableAt; feature indices increase within each kind.
//
// Returns:
//   - A detached value; the zero Pair is not a successful match.
//
// Determinism:
//   - Price order and maximal eligible feature index uniquely identify each pair.
//
// Complexity:
//   - Space O(1) per pair; O(1) copying after cursor admission.
//
// AI-Hints:
//   - Pair.KnownAt is a publication coordinate, not the feature or price extremum index.
type Pair struct {
	// Price is the current confirmed price anchor, with actual delivery preserved.
	// It appears in at most one pair.
	Price Point
	// Feature is the unique selected feature anchor, with actual delivery preserved.
	// It cannot be selected for another price within the call.
	Feature Point
	// KnownAt is max(Price.AvailableAt, Feature.AvailableAt).
	// Eligibility makes it exactly Price.AvailableAt.
	KnownAt int64
}

// Event witnesses strict geometric divergence between consecutive matched anchors of one kind.
// Its publication coordinate equals the availability of the second price.
//
// Implementation:
//   - Admit two adjacent successful same-kind price anchors without an intervening same-kind miss.
//   - Enforce MaxSpan, check both finite differences and apply strict signed thresholds.
//   - Copy both pairs and publish at the second pair's availability.
//
// Behavior highlights:
//   - One event at most per second pair; neighboring events may share a first/second anchor.
//
// Returns:
//   - A detached value record; Event{} is the absent value returned with ok=false by At.
//
// Errors:
//   - Match returns ErrRange and no artifact if a required difference is nonfinite.
//
// Determinism:
//   - Events follow second-price processing order, including equal delivery groups.
//
// Complexity:
//   - Time O(1), Space O(1) per comparison and witness.
//
// Notes:
//   - Sharing an anchor across events does not mean reusing a feature for another price pair.
//
// AI-Hints:
//   - Count distinct evaluation episodes separately; overlapping witnesses are not independent outcomes.
type Event struct {
	// First is the prior successful same-kind pair in the uninterrupted chain.
	// Its price index precedes Second.Price.Pivot.Index.
	First Pair
	// Second is the current successful pair that satisfies both strict comparisons.
	// At most one Event is associated with this pair as the second anchor.
	Second Pair
	// Kind identifies the signed geometry of the two pairs.
	// Only Bullish and Bearish are published.
	Kind Kind
	// KnownAt is max(First.KnownAt, Second.KnownAt).
	// Nondecreasing delivery makes it exactly Second.KnownAt.
	KnownAt int64
}

// MatchResult owns detached pair and event ledgers in ascending price processing order.
// On success len(Pairs)+Unmatched equals the price input length.
//
// Implementation:
//   - Match admits input and preallocates bounded ledgers, then executes the two-cursor kernel.
//   - The complete result is published only after the final cancellation check.
//
// Behavior highlights:
//   - Pairs contains all matches, not just those producing events; both slices are non-nil on success.
//   - The zero MatchResult is not proof of successful execution; a nil result means no artifact.
//
// Returns:
//   - Caller-owned slices of value records; no references to input arrays or retained kernel state.
//
// Errors:
//   - Match returns nil for every failure; there are no partial ledgers.
//
// Determinism:
//   - The published ordering follows price input order until the owner edits the slices.
//
// Complexity:
//   - Space O(min(p,f)) for allocated ledgers (and O(p) upper bound); At and IsNil are O(1).
//
// Nilability:
//   - IsNil and At accept nil receivers; no graph or core import is required.
//
// Notes:
//   - Concurrent reads are safe without concurrent mutation. Mutating one result cannot affect a later call.
//
// AI-Hints:
//   - Empty successful ledgers differ from an error. Do not reconstruct unmatched runs from event counts.
type MatchResult struct {
	// Pairs stores every successful match in price order, including non-signaling anchors.
	// Non-nil on success; independently owned by the caller.
	Pairs []Pair
	// Events stores all strict divergence witnesses in second-price order.
	// Non-nil on success, with at most one event per matched second anchor.
	Events []Event
	// Unmatched counts price records without an eligible unused feature.
	// A miss clears only that price kind's previous comparison anchor.
	Unmatched int
}

// IsNil reports pointer absence without inspecting or validating the ledgers.
// It implements the structural lvlath nilable convention without importing core.
//
// Implementation:
//   - Compare the receiver directly with nil without dereferencing it.
//
// Behavior highlights:
//   - A typed nil receiver reports true; a non-nil zero result reports false.
//
// Inputs:
//   - r: possibly nil receiver.
//
// Returns:
//   - true exactly when r is nil; does not inspect readiness or slice contents.
//
// Determinism:
//   - Depends only on receiver presence.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - An interface containing a typed nil pointer is not itself nil. Always check Match's error first.
func (r *MatchResult) IsNil() bool { return r == nil }

// At retrieves an event by its ledger position, not an observation index.
// It returns a value copy, or Event{}, false for nil or invalid positions.
//
// Implementation:
//   - Check receiver presence and both bounds before indexing the Events slice.
//   - Return the value record and true for an existing position.
//
// Inputs:
//   - r: possibly nil receiver; i: zero-based event ledger position.
//
// Returns:
//   - Event and true on success, or the zero Event and false otherwise.
//
// Errors:
//   - No error is required for an absent position; the boolean is the absence protocol.
//
// Determinism:
//   - Direct indexing of the caller-owned current ledger.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation or traversal.
//
// Notes:
//   - Safe on nil and zero-value results; concurrent mutation of Events is unsupported.
//
// AI-Hints:
//   - Always check ok; use KnownAt to gate evidence, not the ledger position i.
func (r *MatchResult) At(i int) (Event, bool) {
	if r == nil || i < 0 || i >= len(r.Events) {
		return Event{}, false
	}
	return r.Events[i], true
}

// LatestEvent retrieves the final historical witness in this result's event ledger.
// It avoids repeating the full matching operation when the caller already owns a result.
//
// Implementation:
//   - Stage 1: check receiver presence without dereferencing a nil result.
//   - Stage 2: delegate the last ledger position to At, including the empty case.
//   - Stage 3: return a detached value record or the canonical absent value.
//
// Behavior highlights:
//   - An unmatched or non-signaling price after the final witness does not erase it.
//   - If several events share KnownAt, the final event is the last in price-index order.
//
// Inputs:
//   - r: possibly nil caller-owned result; its event ledger must not be mutated concurrently.
//
// Returns:
//   - Event, true for an existing final entry; Event{}, false for nil or empty results.
//
// Errors:
//   - None; absence is represented by false, not by an error or an inferred event.
//
// Determinism:
//   - The last current ledger entry, without sorting or searching by publication time.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation or recomputation.
//
// Notes:
//   - The method does not validate a caller-edited ledger or establish freshness.
//   - It is safe on nil and zero-value results, just like At.
//
// AI-Hints:
//   - Use the full Events ledger to consume every witness in a complete delivery group.
//   - Check KnownAt against the caller's publication watermark before using a historical event.
func (r *MatchResult) LatestEvent() (Event, bool) {
	// A nil receiver cannot expose the event slice length.
	if r == nil {
		return Event{}, false
	}
	// At owns the bounds and value-copy policy, including len(Events)==0.
	return r.At(len(r.Events) - 1)
}
