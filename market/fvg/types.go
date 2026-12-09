// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg defines value-based gap geometry, filtering policy and result ownership.
// This file specifies public data invariants independently of the detection kernel.
package fvg

// Options defines the absolute width filter in price units.
// The zero value accepts every strictly positive gap; equality at the threshold is inclusive.
//
// Implementation:
//   - Stage 1: validate MinimumWidth as finite and nonnegative.
//   - Stage 2: compare the exact difference of original binary64 boundaries with it.
//   - Stage 3: retain original boundaries without storing a rounded width.
//
// Behavior highlights:
//   - Negative zero is valid and behaves like positive zero.
//   - No epsilon, percentage conversion or price normalization is implicit.
//
// Inputs:
//   - MinimumWidth: finite absolute threshold, in the same units as high and low.
//
// Returns:
//   - Passed by value to Detect; DetectResult also records that value.
//
// Errors:
//   - ErrInvalidOption if MinimumWidth is negative, NaN or infinite.
//
// Determinism:
//   - Identical price bits and threshold value produce identical acceptance decisions.
//
// Complexity:
//   - O(1) storage and validation; O(1) comparison per candidate.
//
// Notes:
//   - A fixed threshold is shared by all bars in one invocation.
//
// AI-Hints:
//   - Do not add relative or tick-based semantics to this absolute threshold.
type Options struct {
	// MinimumWidth is the inclusive lower bound on the exact positive difference.
	MinimumWidth float64
}

// Direction identifies which pair of disjoint bar ranges defines a gap.
// Only Bullish and Bearish are emitted; zero is not a direction.
//
// Implementation:
//   - Stage 1: compare the first and third bar ranges using strict inequalities.
//   - Stage 2: evaluate the exact width for the selected geometry.
//   - Stage 3: store the corresponding direction in the confirmed event.
//
// Behavior highlights:
//   - Valid candle geometry makes bullish and bearish predicates mutually exclusive.
//
// Inputs:
//   - The original high and low boundaries of the first and third bars.
//
// Returns:
//   - Bullish or Bearish in a successful Gap.
//
// Errors:
//   - No direction-specific error; invalid bars are rejected before classification.
//
// Determinism:
//   - A confirmation index can carry at most one direction.
//
// Complexity:
//   - O(1) storage and geometric classification per candidate.
//
// Notes:
//   - Numeric values are stable; they are labels, not signed returns or positions.
//
// AI-Hints:
//   - Do not interpret a direction as a trading recommendation.
type Direction uint8

const (
	// Bullish identifies a third-bar low strictly above the first-bar high.
	// The zone is [high[First], low[ConfirmedAt]] in original price units.
	Bullish Direction = iota + 1
	// Bearish identifies a third-bar high strictly below the first-bar low.
	// The zone is [high[ConfirmedAt], low[First]] in original price units.
	Bearish
)

// Gap records one confirmed three-bar event with original finite boundaries.
// Lower < Upper, Middle = First+1, ConfirmedAt = First+2 in successful results.
//
// Implementation:
//   - Stage 1: identify the strict disjoint geometry on the third closed bar.
//   - Stage 2: check the exact width against the inclusive threshold.
//   - Stage 3: store the three indices, original endpoints and direction by value.
//
// Behavior highlights:
//   - Signed prices and the original zero sign are preserved.
//   - The exact width may exceed MaxFloat64 without invalidating the event.
//   - Future crossings of this interval cannot change the recorded event.
//
// Inputs:
//   - Produced by Detect and its facades from validated closed-bar history.
//
// Returns:
//   - Detached scalar fields; the caller may copy or mutate its own Gap values.
//
// Errors:
//   - No methods on Gap; invalid input is classified before publication by Detect.
//
// Determinism:
//   - Indices are zero-based in the supplied history; ordering is by ConfirmedAt.
//
// Complexity:
//   - O(1) storage and construction per event.
//
// Notes:
//   - The direction identifies the boundary source, not a forecast.
//   - Translate all three indices when combining independently scanned chunks.
//
// AI-Hints:
//   - Never use First or Middle as the signal availability index.
//   - Do not subtract boundaries in float64 to reconstruct the exact width filter.
type Gap struct {
	// First is the index of the oldest bar of the pattern.
	First int
	// Middle is First+1; its prices do not impose an additional impulse filter.
	Middle int
	// ConfirmedAt is First+2, the closed bar at which the event becomes observable.
	ConfirmedAt int
	// Lower is the original lower boundary, not a rounded midpoint or width.
	Lower float64
	// Upper is the original upper boundary; it is strictly greater than Lower.
	Upper float64
	// Direction selects the first/third boundary geometry: Bullish or Bearish.
	Direction Direction
}

// Result contains all confirmed events and the metadata of a successful scan.
// It distinguishes an absent result from a valid history with no detectable gaps.
//
// Implementation:
//   - Stage 1: Detect validates the complete batch and builds the owning event slice.
//   - Stage 2: DetectResult records the input count and validated policy by value.
//   - Stage 3: publish the result after the final cancellation check.
//
// Behavior highlights:
//   - Gaps is non-nil in every successful DetectResult, including short history.
//   - BarCount includes the first two context bars and every other validated bar.
//   - IsNil provides the structural core.Nilable contract without reflection.
//
// Inputs:
//   - Produced by DetectResult from the same inputs accepted by Detect.
//
// Returns:
//   - The caller owns Gaps and may mutate it; Clone creates independent storage.
//
// Errors:
//   - DetectResult returns nil on every detection error, never a partial Result.
//   - IsNil and Clone do not return errors and are safe on nil receivers.
//
// Determinism:
//   - Events preserve Detect's increasing ConfirmedAt order and exact boundary bits.
//
// Complexity:
//   - O(g+1) result storage for g events; IsNil O(1), Clone O(g+1).
//
// Notes:
//   - A manually constructed zero value is not evidence that a history was scanned.
//   - Caller mutation may invalidate metadata or ordering; concurrent mutation is unsupported.
//   - Neither input history nor context nor market identifiers are retained.
//
// Nilability:
//   - A nil pointer represents absence, not an empty successful detection.
//
// AI-Hints:
//   - Check the error before consuming Gaps; use len(Gaps) to count confirmed events.
//   - Do not infer fill status from Result or use BarCount as an event timestamp.
type Result struct {
	// Gaps contains detached events in increasing confirmation order on publication.
	Gaps []Gap
	// BarCount is the number of validated closed bars in this invocation.
	BarCount int
	// Options records the value-copy absolute width policy used for detection.
	Options Options
}

// IsNil reports whether the receiver is nil without dereferencing it.
// It implements the reflect-free nil-state convention used by core.Nilable.
//
// Implementation:
//   - Stage 1: compare the receiver pointer with nil.
//   - Stage 2: return the boolean without reading any fields.
//
// Behavior highlights:
//   - Safe for typed-nil pointers stored in interfaces.
//
// Inputs:
//   - r: possibly nil result receiver.
//
// Returns:
//   - bool: true exactly when r is nil.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pure pointer comparison, independent of event count and metadata.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - An empty but non-nil Result is not nil.
//
// AI-Hints:
//   - Do not replace the pointer comparison with a Gaps nilness or length test.
func (r *Result) IsNil() bool {
	return r == nil
}

// Clone creates a detached value-preserving copy of a result.
// It is useful when separate research consumers need independently mutable event arrays.
//
// Implementation:
//   - Stage 1: return nil for a nil receiver.
//   - Stage 2: copy scalar metadata and allocate exactly the number of stored events.
//   - Stage 3: copy event values and return the independent result.
//
// Behavior highlights:
//   - Preserves the difference between nil and non-nil empty Gaps in caller-built results.
//   - Does not retain the source backing array, even for a zero-length slice with capacity.
//
// Inputs:
//   - r: possibly nil result, not concurrently mutated during copying.
//
// Returns:
//   - *Result: independent copy, or nil if r is nil.
//
// Errors:
//   - None; caller-created values are copied, not revalidated.
//
// Determinism:
//   - Preserves field values, original float64 bits and event order exactly.
//
// Complexity:
//   - Time O(g+1), Space O(g+1) for g stored events.
//
// Notes:
//   - Clone is a synchronous copy with no context parameter, not a new scan.
//
// AI-Hints:
//   - A shallow struct assignment would alias Gaps; use Clone for independent mutation.
func (r *Result) Clone() *Result {
	// Preserve absence without dereferencing a nil receiver.
	if r == nil {
		return nil
	}

	// Copy scalar metadata and preserve nilness independently of slice capacity.
	cloned := *r
	if r.Gaps != nil {
		cloned.Gaps = make([]Gap, len(r.Gaps))
		copy(cloned.Gaps, r.Gaps)
	}
	return &cloned
}
