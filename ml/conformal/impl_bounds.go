// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal implements directed binary64 arithmetic for closed intervals.
// This file owns the single TwoSum expansion kernel shared by scores and predictions.
package conformal

import (
	"context"
	"math"
)

// outward returns the closest representable directional bound of the exact sum a+b.
// The error-free TwoSum transform determines whether round-to-nearest landed inside the bound.
//
// Implementation:
//   - Stage 1: compute the rounded sum and the five TwoSum residual intermediates.
//   - Stage 2: reject any non-finite intermediate and correct only an inward-rounded sum by one ULP.
//   - Stage 3: check the directed endpoint and canonicalize signed zero.
//
// Inputs: finite binary64 operands; up selects +Inf rather than -Inf direction.
// Returns: finite directed bound or ErrNumeric, with no tolerance or saturation.
// Determinism: fixed operation order, explicit binary64 rounding, at most one Nextafter.
// Complexity: Time O(1), Space O(1), no heap allocation on success.
// AI-Hints: do not use an unconditional Nextafter, a FastTwoSum magnitude assumption,
// or the ordinary rounded subtraction alone; all change the declared numeric contract.
func outward(a, b float64, up bool) (float64, error) {
	// Stage 1: keep the exact TwoSum sequence and force binary64 rounding at each step.
	// Explicit conversions prevent evaluation in extended precision across these boundaries.
	s := float64(a + b)
	z := float64(s - a)
	t := float64(s - z)
	u := float64(a - t)
	v := float64(b - z)
	e := float64(u + v)
	// An overflow anywhere in the prescribed transform invalidates the operation,
	// even if the ordinary rounded sum alone would have been finite.
	if !finite(s) || !finite(z) || !finite(t) || !finite(u) || !finite(v) || !finite(e) {
		return 0, ErrNumeric
	}
	// Stage 2: exact a+b equals s+e; the sign of e tells which side needs correction.
	if up && e > 0 {
		// An upper endpoint or nonnegative score was rounded downward.
		s = math.Nextafter(s, math.Inf(1))
	} else if !up && e < 0 {
		// A lower endpoint was rounded upward.
		s = math.Nextafter(s, math.Inf(-1))
	}
	// Stage 3: a required step past MaxFloat64 is an arithmetic failure, not abstention.
	if !finite(s) {
		return 0, ErrNumeric
	}
	// Both signed zeros are numerically equal; the public representation is always +0.
	if s == 0 {
		return 0, nil
	}
	return s, nil
}

// apply expands fully validated rows with the admitted immutable model.
// It allocates only the finite result payload, preserves source order, and never publishes a partial batch.
// Errors: indexed ErrNumeric or ctx.Err. Time O(m), Space O(m) output if finite, O(1) otherwise.
func apply(ctx context.Context, m Calibration, rows []Bounds) (*IntervalResult, error) {
	// Stage 1: observe cancellation at the boundary before allocating any output.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r := &IntervalResult{Finite: m.rank <= m.count, Count: len(rows)}
	if r.Finite {
		// A finite empty batch deliberately receives a non-nil empty slice.
		r.Intervals = make([]Bounds, len(rows))
		// Stage 2: expand both endpoints in original row order.
		for i, b := range rows {
			if err := poll(ctx, i); err != nil {
				return nil, err
			}
			// Round lower toward -Inf and upper toward +Inf; neither may move inward.
			lo, err := outward(b.Lower, -m.radius, false)
			if err != nil {
				return nil, rowError(i, err)
			}
			hi, err := outward(b.Upper, m.radius, true)
			if err != nil {
				return nil, rowError(i, err)
			}
			// Only a complete pair enters the private output buffer.
			r.Intervals[i] = Bounds{Lower: lo, Upper: hi}
		}
	}
	// Stage 3: unavailable models leave Intervals nil; both branches commit only here.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}
