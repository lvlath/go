// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import "errors"

var (
	// ErrNilContext indicates a missing context.
	ErrNilContext = errors.New("logistic: nil context")
	// ErrInvalidPlan indicates an invalid regularization policy.
	ErrInvalidPlan = errors.New("logistic: invalid plan")
	// ErrBadShape indicates inconsistent dimensions.
	ErrBadShape = errors.New("logistic: invalid shape")
	// ErrResource indicates an exceeded allocation limit.
	ErrResource = errors.New("logistic: resource limit")
	// ErrNaNInf indicates a nonfinite feature.
	ErrNaNInf = errors.New("logistic: nonfinite feature")
	// ErrLabel indicates a nonbinary label.
	ErrLabel = errors.New("logistic: label outside binary domain")
	// ErrSingleClass indicates an unbounded unanchored intercept.
	ErrSingleClass = errors.New("logistic: unbounded intercept")
	// ErrNumeric indicates unrepresentable arithmetic or inconsistent verification.
	ErrNumeric = errors.New("logistic: numerical failure")
	// ErrSolver indicates a solver failure with its original cause preserved.
	ErrSolver = errors.New("logistic: solver failure")
	// ErrNilModel indicates an absent or uninitialized model.
	ErrNilModel = errors.New("logistic: uninitialized model")
)
