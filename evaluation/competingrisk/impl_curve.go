// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk evaluates the grouped Aalen-Johansen transition.
// This file owns compensated accumulation, risk conservation and numerical publication.
package competingrisk

import (
	"context"
	"math"
)

// compensated retains the high-order sum and accumulated low-order roundoff.
// Each absorbing cause owns its own accumulator; zero values represent exact zero.
type compensated struct{ sum, correction float64 }

// add accumulates one nonnegative CIF increment with Neumaier compensation.
// The larger-magnitude operand determines the residual reconstruction order.
// Implementation: form the rounded sum, recover the local residual, then publish sum+correction.
// Inputs: x is an admitted finite nonnegative increment; the receiver belongs to one curve.
// Returns: the compensated total, subsequently checked by validateNumeric.
// Complexity: Time O(1), Space O(1); no allocation or shared state.
// AI-Hints: never feed the rounded public total back into the accumulator as its next sum.
func (a *compensated) add(x float64) float64 {
	// Form the high-order sum in binary64.
	t := a.sum + x
	// Recover the residual with the larger operand first; x may exceed the previous sum.
	if math.Abs(a.sum) >= math.Abs(x) {
		a.correction += (a.sum - t) + x
	} else {
		a.correction += (x - t) + a.sum
	}
	// Retain the uncompensated high part separately from its low-order correction.
	a.sum = t
	return a.sum + a.correction
}

// product multiplies a survival probability by a nonnegative transition fraction.
// Invalid operands or a positive product rounded to zero must not become valid probabilities.
// Inputs: a and b are finite nonnegative binary64 values.
// Returns: the rounded product, or zero and ErrNumeric on a domain/range violation.
// Complexity: Time O(1), Space O(1); a positive subnormal result is permitted.
func product(a, b float64) (float64, error) {
	// Reject invalid operands even when two negatives or multiplication by zero mask them.
	if !validProbability(a) || !validProbability(b) {
		return 0, ErrNumeric
	}
	// Test representability after the one specified multiplication.
	v := a * b
	if !validProbability(v) || (a > 0 && b > 0 && v == 0) {
		return 0, ErrNumeric
	}
	return v, nil
}

// curveState owns the pre-transition risk and compensated probability state.
// It is local to one Estimate call; no caller-visible point aliases this state.
type curveState struct {
	y      int
	s      float64
	f1, f2 compensated
}

// advance consumes one nonempty tied group and publishes its post-event probabilities.
// Censors remain in the common denominator until both CIFs and survival have been updated.
// Implementation:
//   - Stage 1: Validate the risk and counts using subtraction before any sum.
//   - Stage 2: Apply both cause increments to the same pre-event survival and update survival.
//   - Stage 3: Validate the probability balance, then remove all observations at this tick.
//
// Behavior highlights: censor-only groups preserve survival bits; complete absorption yields +0.
// Inputs: p contains integer group counts; m is the number of groups including this group.
// Returns: the new point or Point{} and ErrNumeric; on error the private state is discarded.
// Determinism: First and Second use the identical pre-transition s; their accumulators are separate.
// Complexity: Time O(1), Space O(1).
// Notes: this is a private, nontransactional working state; never retry it after an error.
// AI-Hints: neither Y_after=0 nor a small residual authorizes assigning unobserved events.
func (state *curveState) advance(p Point, m int) (Point, error) {
	// Stage 1: capture the risk set before any event or censor removal.
	y, s := state.y, state.s
	p.AtRisk = y
	// Sequential comparisons prove every subsequent subtraction representable.
	if y <= 0 || p.FirstCount < 0 || p.FirstCount > y ||
		p.SecondCount < 0 || p.SecondCount > y-p.FirstCount ||
		p.Censored < 0 || p.Censored > y-p.FirstCount-p.SecondCount {
		return Point{}, ErrNumeric
	}
	// Keep the remainder exact in integer arithmetic before conversion to float64.
	rem := y - p.FirstCount - p.SecondCount
	// A tied group must remove at least one subject; a zero-removal group is not a point.
	if rem == y && p.Censored == 0 {
		return Point{}, ErrNumeric
	}
	// Stage 2: compute both increments before changing the pre-event survival.
	a, err := product(s, float64(p.FirstCount)/float64(y))
	if err != nil {
		return Point{}, err
	}
	b, err := product(s, float64(p.SecondCount)/float64(y))
	if err != nil {
		return Point{}, err
	}
	// Accumulate independently so the cause order cannot change either increment.
	p.FirstCIF = state.f1.add(a)
	p.SecondCIF = state.f2.add(b)
	switch {
	case rem == y:
		// Censor-only group: keep the previous survival bit for bit.
	case rem == 0:
		// Every at-risk subject was absorbed; publish exact positive zero.
		s = 0
	default:
		// Divide the integer remainder by the old risk, then multiply by old survival.
		s, err = product(s, float64(rem)/float64(y))
		if err != nil {
			return Point{}, err
		}
	}
	p.Survival = s
	// Stage 3: report a numerical defect instead of redistributing probability mass.
	if err := validateNumeric(s, p.FirstCIF, p.SecondCIF, m); err != nil {
		return Point{}, err
	}
	// Censors leave only after the common denominator has served both causes.
	state.y, state.s = rem-p.Censored, s
	return p, nil
}

// buildCurve visits each sorted group once and retains exactly m output points.
// It converts a validated private copy into a complete detached curve or no curve at all.
// Implementation: allocate the output once, group consecutive equal times, apply advance,
// and check that all subjects and the previously counted groups were consumed.
// Inputs: ctx is usable; rows are admitted and sorted; m is their unique duration count.
// Returns: points in ascending duration order, nil on cancellation or ErrNumeric.
// Complexity: Time O(n), Space O(m) including the output; O(1) auxiliary state.
// AI-Hints: do not allocate one Point per subject when ties reduce the actual output size.
func buildCurve(ctx context.Context, rows []Subject, m int) ([]Point, error) {
	// The caller has already admitted the worst-case bytes and counted the unique groups.
	points := make([]Point, 0, m)
	state := curveState{y: len(rows), s: 1}
	for i := 0; i < len(rows); {
		// The grouping loop polls cancellation even inside a single large tie.
		p, next, err := group(ctx, rows, i)
		if err != nil {
			return nil, err
		}
		// Guard the exact capacity before append; a mismatch is an internal error.
		if len(points) == m {
			return nil, ErrNumeric
		}
		// One transition consumes the entire tied group, not its individual row order.
		p, err = state.advance(p, len(points)+1)
		if err != nil {
			return nil, err
		}
		// Append only a validated point, then advance the source cursor.
		points = append(points, p)
		i = next
	}
	// Risk exhaustion and group-count agreement are structural, not probability constraints.
	if state.y != 0 || len(points) != m {
		return nil, ErrNumeric
	}
	return points, nil
}
