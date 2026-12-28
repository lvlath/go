// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic defines the canonical fitting and inference facades.
// This file exposes explicit statistical policy and detached coefficient access without alternative mathematics.
package logistic

import "context"

// Fit trains a binary logistic model with slope-only L2 and an explicit balanced intercept prior.
// Success reports the independently recomputed objective and an analytic gradient
// whose computed infinity norm meets the fixed tolerance at the returned point.
//
// Implementation:
//   - Stage 1: validate context, policy, shape, resource bounds, and row labels/features in order.
//   - Stage 2: initialize the intercept from anchored counts and solve the fixed analytic objective with L-BFGS.
//   - Stage 3: recompute objective and gradient independently, scan final margins, then publish the detached model.
//
// Behavior highlights:
//   - The loss numerator includes prior mass, but its denominator is the count of real rows only.
//   - The intercept is always present and never L2-penalized; an unanchored single class is rejected.
//   - The fixed solver profile admits at most 200 accepted steps and 2001 evaluations, with tolerance 1e-8.
//   - No feature preprocessing, clipping, hidden defaults, or partial model is supplied.
//   - Prior mass changes the statistical objective, not the observed count or stopping rule.
//
// Inputs:
//   - ctx: non-nil active context; cancellation is checked throughout the scans and solver.
//   - data: finite row-major features without an intercept column and binary labels, borrowed read-only.
//   - plan: explicit L2 in [1e-12, 1e6] and prior mass in {0} or [1e-9, 1e6].
//
// Returns:
//   - *FitResult: independently verified diagnostics and immutable Model; nil on every failure.
//   - error: nil on success; errors.Is recognizes sentinels and wrapped solver causes.
//
// Errors:
//   - ErrNilContext, ctx.Err(): missing or canceled context before admission.
//   - ErrInvalidPlan: invalid L2 or prior mass, before inspecting data.
//   - ErrBadShape, ErrResource: nonpositive dimensions, resource violations, or length mismatch, in that order.
//   - ErrLabel, ErrNaNInf: first invalid row, checking its label before its features.
//   - ErrSingleClass: no finite intercept for a single-class sample with zero prior.
//   - ErrSolver: solver failure, preserving its entire cause chain including callback errors.
//   - ErrNumeric, ctx.Err(): arithmetic or independent verification failure outside the solver.
//
// Determinism:
//   - Original row and column order; fixed start, solver policy and reduction order; no random choices.
//
// Complexity:
//   - Time O(E*n*d+I*m*d+n*d), Space O((m+1)*d) ordinary workspace, n=Rows, d=Cols, m=8.
//   - E counts callback evaluations and I counts accepted steps; bounded search candidates also cost O(d) each.
//   - Exceptional rational replay has additional variable-precision arithmetic and scratch costs.
//
// Notes:
//   - Concurrent mutation of data during Fit is unsupported; neither X nor Y is retained.
//   - A finite stationary point is not evidence of calibration quality on future observations.
//   - Use one independently fitted model per binary target; execution feasibility and
//     positive financial return are different targets, even on identical feature rows.
//
// AI-Hints:
//   - Do not divide by n+BalancedPriorMass or add an intercept penalty to reproduce another library.
//   - Fit transformations on training rows only; admit labels only after their outcome is known.
//   - Preserve the last separately validated model if the solver fails; never substitute probability 0.5.
func Fit(ctx context.Context, data Data, plan Plan) (*FitResult, error) {
	// Complete public admission before allocating the optimizer workspace.
	k, err := validate(ctx, data, plan)
	if err != nil {
		return nil, err
	}
	// Delegate exclusively to the canonical training kernel.
	return fit(ctx, data, plan, k)
}

// FitL2 trains the explicit no-prior variant of the canonical binary model.
// It is equivalent to Fit with Plan{L2: l2, BalancedPriorMass: 0}, not a fallback or a new solver.
//
// Implementation:
//   - Stage 1: select zero prior mass and the caller's explicit regularization.
//   - Stage 2: delegate admission and optimization to Fit.
//   - Stage 3: return its complete diagnostics and error unchanged.
//
// Behavior highlights:
//   - Both label classes must be present; single-class data return ErrSingleClass.
//
// Inputs:
//   - ctx: non-nil active context.
//   - data: borrowed read-only sample in the original feature basis.
//   - l2: finite slope penalty in [1e-12, 1e6], in mean-loss units.
//
// Returns:
//   - *FitResult: canonical detached result, or nil on error.
//
// Errors:
//   - Exactly the Fit error classes and precedence for zero prior mass.
//
// Determinism:
//   - Identical to the corresponding explicit Fit call.
//
// Complexity:
//   - Identical to Fit; no additional matrix or workspace.
//
// Notes:
//   - No automatic prior is inserted after rejection.
//
// AI-Hints:
//   - Use explicit Fit with positive prior mass when an anchored single-class window is admissible.
func FitL2(ctx context.Context, data Data, l2 float64) (*FitResult, error) {
	// Do not retry an unanchored single-class sample with a different statistical policy.
	return Fit(ctx, data, Plan{L2: l2, BalancedPriorMass: 0})
}

// Predict evaluates a single finite row in the original fitted feature basis.
// The result preserves both the uncut logit and its independently rounded sigmoid probability.
//
// Implementation:
//   - Stage 1: validate context, model readiness, row shape, then finite features.
//   - Stage 2: compute the compensated linear predictor, replaying dangerous arithmetic if needed.
//   - Stage 3: compute the stable sigmoid and check cancellation before publication.
//
// Behavior highlights:
//   - Finite extreme logits may produce exact binary64 probability endpoints zero or one.
//   - No threshold, imputation, intercept column, or feature scaling is applied implicitly.
//
// Inputs:
//   - ctx: non-nil active context.
//   - row: borrowed read-only finite features in training column order, length equal to Cols.
//
// Returns:
//   - *PredictionResult: detached finite logit and probability in [0,1]; nil on error.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrNilModel, ErrBadShape, ErrNaNInf: admission in that order.
//   - ErrNumeric: unrepresentable final logit after exact replay; ctx.Err() during computation.
//
// Determinism:
//   - Intercept first, then features in ascending order, matching the training kernel.
//
// Complexity:
//   - Time O(d), ordinary Space O(1); exceptional rational scratch adds wide arithmetic.
//
// Notes:
//   - Independent read-only predictions on a fitted Model can run concurrently.
//   - Nil and zero-value models return ErrNilModel after context admission.
//
// AI-Hints:
//   - Reuse training transformations; never reconstruct a finite logit from a saturated probability.
func (m *Model) Predict(ctx context.Context, row []float64) (*PredictionResult, error) {
	// Keep validation and inference on the same canonical path for every public prediction.
	return m.predict(ctx, row)
}

// PredictProbability returns only the probability component of a canonical prediction.
// It is a convenience projection for consumers that do not need logit-space diagnostics.
//
// Implementation:
//   - Stage 1: delegate context, model and feature admission to Predict.
//   - Stage 2: use its shared predictor and numerical policy.
//   - Stage 3: project Probability on success; return zero and the original error on failure.
//
// Behavior highlights:
//   - The zero returned with an error is not a valid prediction and must not be consumed.
//
// Inputs:
//   - ctx: active context; row: finite features in the fitted basis, borrowed read-only.
//
// Returns:
//   - float64: rounded probability in [0,1] on success, zero on error.
//
// Errors:
//   - Exactly the same classes and precedence as Predict, including nil receiver behavior.
//
// Determinism:
//   - Identical probability to Predict for the same model and row.
//
// Complexity:
//   - Time O(d), ordinary Space O(1), with the same exceptional replay as Predict.
//
// Notes:
//   - This projection deliberately discards Logit; it introduces no independent inference kernel.
//
// AI-Hints:
//   - Prefer Predict for logit-space loss or extreme-score diagnostics; always check the error first.
func (m *Model) PredictProbability(ctx context.Context, row []float64) (float64, error) {
	// Evaluate through the canonical artifact, preserving its full error precedence.
	prediction, err := m.Predict(ctx, row)
	if err != nil {
		return 0, err
	}
	// Discard only the logit; a successful rounded endpoint is not a missing value.
	return prediction.Probability, nil
}

// Coefficients returns an independent intercept-first copy of the fitted coordinates.
// Editing the copy cannot change the model or a later prediction.
//
// Implementation:
//   - Stage 1: reject a nil or uninitialized receiver.
//   - Stage 2: allocate and copy the private coefficient vector.
//   - Stage 3: transfer ownership of the detached slice to the caller.
//
// Behavior highlights:
//   - Index zero is b; indices 1..d correspond to the original feature columns.
//
// Inputs:
//   - m: model produced by successful Fit, possibly shared for concurrent read-only access.
//
// Returns:
//   - []float64: caller-owned length d+1 vector, or nil on error.
//
// Errors:
//   - ErrNilModel: nil or zero-value receiver.
//
// Determinism:
//   - The same binary64 coordinates in intercept-first order on every read.
//
// Complexity:
//   - Time O(d), Space O(d), including the detached copy.
//
// Notes:
//   - The model does not retain the training sample; coefficients alone do not encode feature provenance.
//
// AI-Hints:
//   - IsNil is not a readiness test. Check Coefficients or Predict errors on zero-value receivers.
func (m *Model) Coefficients() ([]float64, error) {
	// A non-nil zero-value receiver still has no fitted coefficient vector.
	if !m.ready() {
		return nil, ErrNilModel
	}
	// Detach backing storage so callers cannot mutate a shared fitted model.
	return append([]float64(nil), m.weights...), nil
}
