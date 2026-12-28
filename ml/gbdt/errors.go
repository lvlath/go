// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt defines the sentinel-first failure taxonomy.
// This file separates admission failures from arithmetic and cancellation.
package gbdt

import "errors"

var (
	// ErrNilContext identifies a nil context interface.
	// No context method is called before this check.
	ErrNilContext = errors.New("gbdt: nil context")
	// ErrPlan identifies an invalid or nonfinite configuration field.
	// It precedes sample shape and budget admission.
	ErrPlan = errors.New("gbdt: invalid plan")
	// ErrShape identifies invalid dimensions, lengths or an impossible MinLeaf.
	// An unrepresentable feature-cell product is a shape error.
	ErrShape = errors.New("gbdt: invalid shape")
	// ErrValue identifies a nonfinite feature or nonbinary label.
	// Feature validation precedes label validation during Fit.
	ErrValue = errors.New("gbdt: invalid value")
	// ErrClass identifies a training sample containing only one class.
	// It is checked after all labels have been admitted.
	ErrClass = errors.New("gbdt: single class")
	// ErrModel identifies an uninitialized model during Predict.
	// It precedes prediction shape admission.
	ErrModel = errors.New("gbdt: invalid model")
	// ErrBudget identifies a cell, worst-case node or payload byte limit violation.
	// The requested plan is never silently reduced; the logical payload also
	// respects the documented portable byte ceiling.
	ErrBudget = errors.New("gbdt: resource limit")
	// ErrNumeric identifies nonfinite arithmetic in the admitted computation.
	// The entire pending result is discarded.
	ErrNumeric = errors.New("gbdt: non-finite arithmetic")
)
