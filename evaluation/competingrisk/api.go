// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package competingrisk

import "context"

// Estimate computes the nonparametric Aalen-Johansen curve for two causes.
// All histories start at zero; censoring is right-inclusive at the last known tick.
// Implementation:
//   - Admit context, budget, and original rows before allocation.
//   - Copy and sort histories; group equal times and run one probability kernel.
//   - Check cancellation before publishing the detached curve.
//
// Behavior highlights: both causes share the pre-event survival and risk set.
// Inputs: ctx must be usable; rows are borrowed read-only; maxRows is in [1,10000000].
// Returns: caller-owned curve, or nil on every error (including cancellation).
// Errors: ErrNilContext, context error, ErrBudget, ErrEmpty, ErrTime, ErrCause,
// and ErrNumeric at their respective admission or arithmetic stages.
// Determinism: ascending unique durations, integer counts for ties.
// Complexity: O(n log n) time and O(n) space including copy and output.
// Notes: standard sorting is not interruptible; concurrent input mutation is unsupported.
// AI-Hints: do not treat competing events as censoring or extrapolate beyond support.
func Estimate(ctx context.Context, rows []Subject, maxRows int) (*CurveResult, error) {
	if ctx == nil {
		return nil, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateBudget(len(rows), maxRows); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, ErrEmpty
	}
	if err := validateRows(ctx, rows); err != nil {
		return nil, err
	}
	ordered, m, err := prepare(ctx, rows)
	if err != nil {
		return nil, err
	}
	points, err := buildCurve(ctx, ordered, m)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return &CurveResult{Initial: len(rows), Points: points}, nil
}
