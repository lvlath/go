// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements the single-row inference kernel.
// This file separates public admission from the shared predictor and probability publication.
package logistic

import "context"

// ready distinguishes an initialized fitted model from nil and zero receivers.
// Pointer presence alone is insufficient; at least an intercept and one slope must exist.
// Complexity: O(1) time and space. The private coefficients are immutable after Fit.
func (m *Model) ready() bool {
	return !m.IsNil() && len(m.weights) >= 2
}

// predict computes one admitted feature row using the same logit as the training objective.
// Implementation: context, initialized model, row length, finite features, logit, probability, publication.
// Errors: ErrNilContext, ctx.Err(), ErrNilModel, ErrBadShape, ErrNaNInf or ErrNumeric.
// Determinism: original feature order; no clipping or learned preprocessing in this kernel.
// Complexity: O(d) ordinary time, O(1) scratch; exact replay has additional rational work.
func (m *Model) predict(ctx context.Context, row []float64) (*PredictionResult, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if !m.ready() {
		return nil, ErrNilModel
	}
	if len(row) != len(m.weights)-1 {
		return nil, ErrBadShape
	}
	if err := validateRow(ctx, row); err != nil {
		return nil, err
	}
	z, err := logit(ctx, m.weights, row)
	if err != nil {
		return nil, err
	}
	// Compute the endpoint-safe probability before the final publication gate.
	p := sigmoid(z)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &PredictionResult{Logit: z, Probability: p}, nil
}
