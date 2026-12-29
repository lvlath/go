// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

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
// Zero is invalid; ties across different subjects do not impose cause priority.
type Cause uint8

const (
	// First identifies the first absorbing cause.
	First Cause = 1
	// Second identifies the competing absorbing cause.
	Second Cause = 2
	// Censor identifies the last confirmed event-free tick, inclusive.
	Censor Cause = 3
)

// Subject describes one history starting at zero on a common discrete grid.
// The caller resolves ambiguous causes and normalizes time before estimation.
type Subject struct {
	// Duration is the nonnegative event or last confirmed tick.
	Duration int64
	// Cause is the exclusive observed outcome.
	Cause Cause
}

// Point describes one unique observed time and its post-event probabilities.
// Counts refer to Time, not to a later query coordinate.
type Point struct {
	// Time is the observed tick.
	Time int64
	// AtRisk counts subjects before all removals at Time.
	AtRisk int
	// FirstCount counts first-cause events at Time.
	FirstCount int
	// SecondCount counts second-cause events at Time.
	SecondCount int
	// Censored counts right-censored subjects at Time.
	Censored int
	// Survival is the estimated probability of remaining event-free.
	Survival float64
	// FirstCIF is the cumulative incidence of First.
	FirstCIF float64
	// SecondCIF is the cumulative incidence of Second.
	SecondCIF float64
}

// CurveResult owns the detached, right-continuous cohort estimate.
// Preserve Points unchanged for queries and concurrent read-only access.
type CurveResult struct {
	// Initial is the admitted cohort size.
	Initial int
	// Points contains one point per unique duration in ascending order.
	Points []Point
}

// IsNil reports pointer identity, not statistical validity.
// A non-nil zero value is not an estimated curve.
func (c *CurveResult) IsNil() bool { return c == nil }

var _ interface{ IsNil() bool } = (*CurveResult)(nil)

// At returns the last observed point at or before t within support.
// Before the first point it returns the initial state at t; outside support it
// returns Point{}, false. It never extrapolates, even after complete absorption.
// Implementation: reject invalid support, then binary-search the first time > t.
// Complexity: O(log m) time, O(1) space; no allocations or mutation.
// Notes: nil and empty receivers are safe; preserve the original Points order.
// AI-Hints: counts belong to the returned Time, not necessarily to t.
func (c *CurveResult) At(t int64) (Point, bool) {
	if c == nil || len(c.Points) == 0 || t < 0 || t > c.Points[len(c.Points)-1].Time {
		return Point{}, false
	}
	i := sort.Search(len(c.Points), func(i int) bool { return c.Points[i].Time > t })
	if i == 0 {
		return Point{Time: t, AtRisk: c.Initial, Survival: 1}, true
	}
	return c.Points[i-1], true
}
