// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import "context"

// Fit validates the sample and minimizes the regularized mean binary loss.
// A successful result has a verified gradient infinity norm at most 1e-8.
// Inputs are borrowed read-only during fitting; the model retains neither X nor Y.
// Ordinary time per evaluation is O(rows*cols); workspace is O(cols).
// Errors preserve cancellation and solver causes through errors.Is.
func Fit(ctx context.Context, data Data, plan Plan) (*FitResult, error) {
	k, e := validate(ctx, data, plan)
	if e != nil {
		return nil, e
	}
	return fit(ctx, data, plan, k)
}

// Predict evaluates the shared linear predictor and stable sigmoid.
// The row must contain finite features in the original training basis.
// Ordinary time is O(cols), with O(1) scratch; exact replay uses rational scratch.
func (m *Model) Predict(ctx context.Context, row []float64) (*PredictionResult, error) {
	return m.predict(ctx, row)
}

// Coefficients returns an independent intercept-first copy of fitted coefficients.
// Nil and uninitialized models return ErrNilModel; time and space are O(cols).
func (m *Model) Coefficients() ([]float64, error) {
	if m == nil || len(m.weights) < 2 {
		return nil, ErrNilModel
	}
	return append([]float64(nil), m.weights...), nil
}
