// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk defines the two-cause cohort and its detached probability curve.
// This file owns stable outcome codes, value carriers and nil-safe support queries.
package competingrisk

import "sort"

const (
	// maxSubjects limits the number of unweighted histories admitted by Estimate.
	maxSubjects = 10_000_000
	// pollInterval bounds the logical work between cancellation checks.
	pollInterval = 256
	// residualFactor scales the floating-point conservation tolerance.
	residualFactor = 32
	// epsilon is the spacing above one in binary64.
	epsilon = 0x1p-52
)

// Cause identifies a mutually exclusive terminal observation.
// It distinguishes an absorbing event from loss of further observation.
// Implementation: Estimate validates the three stable codes before grouping.
// Behavior highlights: Censor is not a third absorbing state; zero is invalid.
// Inputs: one caller-classified outcome per subject.
// Returns: a reference-free scalar code; unknown values yield ErrCause at admission.
// Determinism: tied subjects contribute counts; codes never determine event priority.
// Complexity: Time O(1), Space O(1) per value.
// Notes: no implicit mapping of an ambiguous double touch to either cause.
// AI-Hints: use an external classification or report two sensitivity scenarios.
type Cause uint8

const (
	// First identifies the first absorbing cause (stable code 1).
	// Its cumulative probability is FirstCIF, not the conditional hazard.
	First Cause = 1
	// Second identifies the competing absorbing cause (stable code 2).
	// Its events leave the common risk set and contribute to SecondCIF.
	Second Cause = 2
	// Censor identifies the last confirmed event-free tick, inclusive (stable code 3).
	// It removes observation after events at that tick, without absorbing probability.
	Censor Cause = 3
)

// Subject describes one history starting at zero on a common discrete grid.
// The caller resolves ambiguous causes and normalizes time before estimation.
// Implementation: validate original order, copy by value, then group by Duration.
// Behavior highlights: zero duration is admitted, including a zero-follow-up censor.
// Inputs: Duration >= 0 and Cause in {First, Second, Censor}.
// Returns: a reference-free record, borrowed read-only during Estimate.
// Errors: ErrTime precedes ErrCause within an original row.
// Determinism: the duration alone orders groups, not event priority within a tie.
// Complexity: Time O(1), Space O(1) per subject.
// Notes: the zero Subject is invalid because Cause is zero.
// AI-Hints: never turn partial exits into multiple subjects or use a recovered quote as censor time.
type Subject struct {
	// Duration is the nonnegative event or last confirmed tick.
	// It counts normalized steps from a common origin, not an absolute timestamp.
	Duration int64
	// Cause is the exclusive observed outcome.
	// It must have exactly one of the three stable codes.
	Cause Cause
}

// Point describes one unique observed time and its post-event probabilities.
// Counts refer to Time, not to a later query coordinate.
// Implementation: count all observations at Time, transition both causes, then remove censors.
// Behavior highlights: AtRisk includes all same-tick events and censors.
// Returns: value-only evidence with exact integer counts and compensated binary64 CIFs.
// Errors: no point is published on a failed Estimate; At reports unavailable support separately.
// Determinism: ascending unique durations; no cause ordering within a group.
// Complexity: Time O(1), Space O(1) per point.
// Notes: the synthesized initial point has zero counts; a zero Point alone is not availability.
// AI-Hints: distinguish a previous point's witness counts from the risk at an unobserved query tick.
type Point struct {
	// Time is the group coordinate, or the requested pre-first-point coordinate.
	// A step query between groups retains the original witness time.
	Time int64
	// AtRisk counts subjects before all removals at Time.
	// The synthesized initial point uses the admitted cohort size.
	AtRisk int
	// FirstCount counts first-cause events at Time.
	// It is a group count, not cumulative or conditional probability.
	FirstCount int
	// SecondCount counts second-cause events at Time.
	// It shares the FirstCount denominator AtRisk.
	SecondCount int
	// Censored counts right-censored subjects at Time.
	// They are still at risk for events at this coordinate.
	Censored int
	// Survival is the estimated probability of remaining event-free.
	// It may remain positive even after the final subject is censored.
	Survival float64
	// FirstCIF is the cumulative incidence of First.
	// It uses overall pre-event survival, never one minus cause-specific KM.
	FirstCIF float64
	// SecondCIF is the cumulative incidence of Second.
	// It shares the same pre-event survival with FirstCIF.
	SecondCIF float64
}

// CurveResult owns the detached, right-continuous cohort estimate.
// Preserve Points unchanged for queries and concurrent read-only access.
// Implementation: Estimate publishes one point per distinct duration after final checks.
// Behavior highlights: nil and empty values have no support; IsNil tests only pointer identity.
// Inputs: a successfully admitted unweighted cohort through Estimate.
// Returns: caller-owned detached storage; no retained reference to input histories.
// Errors: Estimate publishes nil on all failures; At reports unavailable times with false.
// Determinism: strictly ascending unique Time values.
// Complexity: O(m) retained space; At takes O(log m) time and O(1) space.
// Notes: concurrent mutation of Points, Initial or the input during Estimate is unsupported.
// AI-Hints: preserve point order and use a common supported horizon when comparing cohorts.
type CurveResult struct {
	// Initial is the admitted cohort size.
	// It is positive on every successful Estimate.
	Initial int
	// Points contains one point per unique duration in ascending order.
	// It is detached, nonempty and must remain unchanged for safe queries.
	Points []Point
}

// IsNil reports pointer identity, not statistical validity.
// A non-nil zero value is not an estimated curve.
// Implementation: compare the receiver to nil, without dereferencing it.
// Inputs: a possibly nil receiver, including a typed nil in a non-nil interface.
// Returns: true exactly when the pointer is nil.
// Errors: none; nil receivers are supported.
// Determinism: pure pointer identity, independent of the curve contents.
// Complexity: Time O(1), Space O(1).
// AI-Hints: check Estimate's error and At's availability separately.
func (c *CurveResult) IsNil() bool { return c == nil }

var _ interface{ IsNil() bool } = (*CurveResult)(nil)

// At returns the last observed point at or before t within support.
// Before the first point it returns the initial state at t; outside support it
// returns Point{}, false. It never extrapolates, even after complete absorption.
// Implementation:
//   - Stage 1: reject a nil/empty receiver or a time outside [0,last.Time].
//   - Stage 2: binary-search the first point strictly after t.
//   - Stage 3: synthesize the initial state or return the preceding stored value.
//
// Behavior highlights: right continuity; an exact observed time selects that group's point.
// Inputs: t is a normalized duration on the curve's grid; c is an unchanged result.
// Returns: Point and true if supported; Point{}, false otherwise.
// Errors: none; unavailable support is not an error or a numeric zero observation.
// Determinism: select the last Time <= t, or synthesize the pre-first-point state.
// Complexity: Time O(log m), Space O(1); no allocations or mutation.
// Notes: nil and empty receivers are safe; preserve the original Points order.
// AI-Hints: counts belong to the returned Time, not necessarily to t.
func (c *CurveResult) At(t int64) (Point, bool) {
	// Check nil and emptiness before reading the last supported time.
	if c == nil || len(c.Points) == 0 || t < 0 || t > c.Points[len(c.Points)-1].Time {
		return Point{}, false
	}
	// Find the first strictly later point, avoiding t+1 overflow at MaxInt64.
	i := sort.Search(len(c.Points), func(i int) bool { return c.Points[i].Time > t })
	// A nonnegative query before the first group sees the initial cohort.
	if i == 0 {
		return Point{Time: t, AtRisk: c.Initial, Survival: 1}, true
	}
	// The preceding value includes all transitions at its original witness time.
	return c.Points[i-1], true
}
