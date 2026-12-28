// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic defines the stable error taxonomy for fitting and prediction.
// This file is the sole source of sentinel identities; callers classify failures with errors.Is.
package logistic

import "errors"

var (
	// ErrNilContext indicates a missing context before any other admission check.
	// It is distinct from cancellation of a non-nil context.
	ErrNilContext = errors.New("logistic: nil context")
	// ErrInvalidPlan indicates a nonfinite or out-of-domain L2/prior policy.
	// Fit returns it before inspecting sample dimensions or values.
	ErrInvalidPlan = errors.New("logistic: invalid plan")
	// ErrBadShape indicates nonpositive dimensions or a required slice length mismatch.
	// Predict also uses it for a row outside the model's feature dimension.
	ErrBadShape = errors.New("logistic: invalid shape")
	// ErrResource indicates a declared row, feature, or feature-cell limit violation.
	// Fit checks the bound before multiplication, length checks or workspace allocation.
	ErrResource = errors.New("logistic: resource limit")
	// ErrNaNInf indicates a nonfinite caller-supplied feature.
	// The first invalid row is checked after its own label, before the single-class gate.
	ErrNaNInf = errors.New("logistic: nonfinite feature")
	// ErrLabel indicates a label outside the binary domain {0,1}.
	// It has priority over invalid features in that same row and the single-class gate.
	ErrLabel = errors.New("logistic: label outside binary domain")
	// ErrSingleClass indicates that the unpenalized intercept has no finite minimizer.
	// It applies only after complete sample validation when all labels agree and prior mass is zero.
	ErrSingleClass = errors.New("logistic: unbounded intercept")
	// ErrNumeric indicates unrepresentable required arithmetic or inconsistent final verification.
	// Callback failures may also carry ErrSolver and the optimizer's original error chain.
	ErrNumeric = errors.New("logistic: numerical failure")
	// ErrSolver identifies a failure at the L-BFGS boundary.
	// The original solver and callback causes are retained via errors.Join, never replaced by this sentinel.
	ErrSolver = errors.New("logistic: solver failure")
	// ErrNilModel indicates a nil or uninitialized Model receiver.
	// Pointer presence alone does not establish initialization; no prediction or coefficient copy is returned.
	ErrNilModel = errors.New("logistic: uninitialized model")
)
