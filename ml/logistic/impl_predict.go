// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements the single-row inference kernel.
// This file separates public admission from the shared predictor and probability publication.
package logistic

import "context"

// ready distinguishes an initialized fitted model from nil and zero receivers.
// Pointer presence alone is insufficient; at least an intercept and one slope must exist.
// Inputs: a possibly nil Model pointer. Returns true only with an initialized vector.
// Determinism: pointer presence and vector length, neither modified by inference.
// Complexity: O(1) time and space. The private coefficients are immutable after Fit.
// AI-Hints: never replace readiness with !IsNil alone; a non-nil zero Model is invalid.
func (m *Model) ready() bool {
	return !m.IsNil() && len(m.weights) >= 2
}

// predict computes one admitted feature row using the same logit as the training objective.
// Implementation:
//   - Stage 1: admit context, model readiness, row shape and every finite feature in order.
//   - Stage 2: call the shared unclipped logit and stable sigmoid.
//   - Stage 3: check cancellation before publishing independent scalar diagnostics.
//
// Behavior highlights: a finite logit can yield an endpoint probability; no saturation policy changes the logit.
// Inputs: active ctx, immutable fitted m, and a caller-owned row in the original feature basis.
// Returns: detached PredictionResult or nil on any failure.
// Errors: ErrNilContext, ctx.Err(), ErrNilModel, ErrBadShape, ErrNaNInf or ErrNumeric.
// Determinism: original feature order; no clipping or learned preprocessing in this kernel.
// Complexity: O(d) ordinary time, O(1) scratch; exact replay has additional rational work.
// Notes: concurrent reads of m are safe; mutation of row during the call is unsupported.
// AI-Hints: do not add an intercept column or fit new feature scaling for this row.
func (m *Model) predict(ctx context.Context, row []float64) (*PredictionResult, error) {
	// Cancellation and a missing context precede all receiver and data checks.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Only a successfully fitted receiver may access coefficient storage.
	if !m.ready() {
		return nil, ErrNilModel
	}
	// The implicit intercept is not part of the caller's row.
	if len(row) != len(m.weights)-1 {
		return nil, ErrBadShape
	}
	// Preserve the first invalid feature and cooperative cancellation before arithmetic.
	if err := validateRow(ctx, row); err != nil {
		return nil, err
	}
	// Reuse the training predictor so range recovery and accumulation order cannot drift.
	z, err := logit(ctx, m.weights, row)
	if err != nil {
		return nil, err
	}
	// Compute the endpoint-safe probability before the final publication gate.
	p := sigmoid(z)
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return &PredictionResult{Logit: z, Probability: p}, nil
}
