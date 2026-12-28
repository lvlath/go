// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

// Data describes a borrowed row-major binary classification sample.
// Features exclude the intercept column; callers must not mutate during Fit.
type Data struct {
	// Rows is the number of observations.
	Rows int
	// Cols is the number of features per observation.
	Cols int
	// X contains consecutive finite feature rows.
	X []float64
	// Y contains one binary label per row.
	Y []uint8
}

// Plan defines explicit regularization in mean-loss units.
// The zero plan is invalid; no defaults are inferred.
type Plan struct {
	// L2 penalizes slopes only, in [1e-12, 1e6].
	L2 float64
	// BalancedPriorMass anchors the intercept at zero-feature pseudo observations.
	BalancedPriorMass float64
}

// FitResult describes one verified stationary point.
// Diagnostics refer to the same immutable model.
type FitResult struct {
	// Model is the detached fitted predictor.
	Model *Model
	// Objective is the regularized mean loss.
	Objective float64
	// GradientInf is the largest absolute derivative.
	GradientInf float64
	// MaxAbsLogit is the largest absolute training logit.
	MaxAbsLogit float64
	// Iterations counts accepted solver steps.
	Iterations int
	// Evaluations counts solver callback invocations only.
	Evaluations int
	// Positives counts positive training labels.
	Positives int
	// Rows counts training observations.
	Rows int
	// SingleClass reports a prior-anchored single-class sample.
	SingleClass bool
	// StrictlySeparatedAtFit reports strict signed margins on a mixed sample.
	StrictlySeparatedAtFit bool
}

// Model owns immutable coefficients in intercept-first order.
// A zero Model is uninitialized; concurrent reads are safe.
type Model struct{ weights []float64 }

// PredictionResult preserves the logit separately from its rounded probability.
// Probability may round to either endpoint without clipping the logit.
type PredictionResult struct {
	// Logit is the finite linear predictor.
	Logit float64
	// Probability is the stable sigmoid of Logit.
	Probability float64
}
