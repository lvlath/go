// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal validates the numerical domain and resource policy.
// This file keeps admission separate from arithmetic so later malformed rows win over earlier overflow.
package conformal

import (
	"context"
	"math"
)

// finite accepts precisely the finite binary64 domain, including both zeros and subnormals.
// It never applies a tolerance or rewrites an input; Time O(1), Space O(1).
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// validBounds admits finite, ordered closed bounds; equality denotes a point prediction.
// Inverted bounds are not repaired because that would change the caller's forecast. O(1) time/space.
func validBounds(b Bounds) bool {
	return finite(b.Lower) && finite(b.Upper) && b.Lower <= b.Upper
}

// validPlan admits exact fractions strictly between zero and one and the bounded rank domain.
// Unreduced fractions require no normalization; the ratio is used exactly. O(1) time/space.
func validPlan(p Plan) bool {
	return p.Alpha.Num > 0 && p.Alpha.Num < p.Alpha.Den && p.MaxRows > 0 && p.MaxRows <= MaxRowsLimit
}

// admitContext rejects a nil interface before calling Err on a usable context.
// A pre-existing context error is returned unchanged, before any domain validation. O(1) overhead.
func admitContext(ctx context.Context) error {
	if ctx == nil {
		return ErrNilContext
	}
	return ctx.Err()
}

// budget admits a nonnegative length obtained from len and a positive fixed element size.
// Division before multiplication prevents signed-int overflow in the requested payload size.
// It checks payload representability rather than available heap memory. Time/space O(1).
func budget(n, limit, size int) error {
	// Both the explicit row limit and architecture-dependent byte bound are mandatory.
	if n > limit || n > int(^uint(0)>>1)/size {
		return ErrBudget
	}
	return nil
}

// poll checks context at zero and every pollStride rows in a deterministic sequential pass.
// Other iterations do not invoke the context; explicit phase checks bound gaps between passes.
// It preserves ctx.Err without replacing cancellation/deadline classification. O(1) overhead.
func poll(ctx context.Context, i int) error {
	if i%pollStride == 0 {
		return ctx.Err()
	}
	return nil
}

// validateExamples checks all calibration rows without evaluating any score.
// Bounds precede target within each row; source index alone is included in errors.
// Time O(n), Space O(1); cancellation is checked at the first row, stride and phase exit.
func validateExamples(ctx context.Context, rows []Example) error {
	for i, r := range rows {
		// Poll before reading the next logical block of observations.
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Reject non-finite or crossed quantiles, even if the target is also invalid.
		if !validBounds(r.Base) {
			return rowError(i, ErrBounds)
		}
		// Missing or non-finite targets are not converted into zero scores.
		if !finite(r.Target) {
			return rowError(i, ErrValue)
		}
	}
	// Do not admit the next phase after a cancellation observed on the final block.
	return ctx.Err()
}

// validatePredictions checks every prediction before the expansion kernel is entered.
// It applies equally to finite and unavailable models; no partial validation is accepted.
// Time O(m), Space O(1); error order follows original row order.
func validatePredictions(ctx context.Context, rows []Bounds) error {
	for i, r := range rows {
		// Use the same logical checkpoint stride as the calibration pass.
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Do not reorder endpoints or evaluate even a provisional interval yet.
		if !validBounds(r) {
			return rowError(i, ErrBounds)
		}
	}
	return ctx.Err()
}

// validModel checks that the private snapshot is usable and consistent with its exact rank.
// The valid marker separates the zero value from a fitted model, including unavailable models.
//
// Implementation:
//   - Stage 1: reject an unpublished model before reading its configuration.
//   - Stage 2: re-admit the frozen count and plan via the checked rank boundary.
//   - Stage 3: require exact rank identity and a finite canonical nonnegative radius.
//
// Behavior highlights:
//   - An unavailable model requires canonical +0; a finite zero radius is valid.
//
// Inputs: m, a value copy of the private fitted state.
// Returns: true only for consistent, published state; no mutation or allocation.
// Errors: Apply translates false to ErrModel, not a training-plan error.
// Determinism: fixed field comparisons and exact integer arithmetic.
// Complexity: Time O(1), Space O(1).
// Notes: validity is structural, not proof of external model or dataset identity.
// AI-Hints: do not infer validity or availability from radius alone.
func validModel(m Calibration) bool {
	// Never admit the uninitialized zero model.
	if !m.valid {
		return false
	}
	// Recompute the rank from the same frozen configuration used by Fit.
	k, err := (Plan{Alpha: m.alpha, MaxRows: m.limit}).Rank(m.count)
	// Reject any count/plan inconsistency or mismatch before reading predictions.
	return err == nil && m.rank == k &&
		finite(m.radius) && !math.Signbit(m.radius) &&
		(m.rank <= m.count || m.radius == 0)
}
