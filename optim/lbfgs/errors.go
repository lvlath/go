// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs classifies all public failures at one boundary.
// These sentinel identities are stable across validation, callback and numerical stages.
package lbfgs

import "errors"

var (
	// ErrNilContext indicates the context interface is nil.
	// Admission stops before inspecting the objective, plan or caller-owned vector.
	ErrNilContext = errors.New("lbfgs: nil context")

	// ErrNilObjective indicates the objective function is nil.
	// An active context is checked first; no callback is attempted.
	ErrNilObjective = errors.New("lbfgs: nil objective")

	// ErrBadShape indicates the initial vector is empty.
	// The solver requires a positive dimension.
	ErrBadShape = errors.New("lbfgs: invalid dimension")

	// ErrInvalidPlan indicates an explicit plan violates its domain.
	// No defaults replace missing fields.
	ErrInvalidPlan = errors.New("lbfgs: invalid plan")

	// ErrResource indicates the dimension or workspace exceeds admission.
	// Dimension and complete vector payload must fit the admitted capacity and native int.
	// This is a preallocation admission error, not recovery from runtime memory exhaustion.
	ErrResource = errors.New("lbfgs: resource limit")

	// ErrNaNInf indicates a supplied value is NaN or infinity.
	// Callback violations also preserve ErrObjective; inspect both classes with errors.Is.
	// Finite operands producing unrepresentable arithmetic instead yield ErrNumeric.
	ErrNaNInf = errors.New("lbfgs: nonfinite value")

	// ErrObjective indicates the callback fails or omits a finite gradient.
	// Original causes and simultaneous context cancellation remain visible through errors.Is.
	ErrObjective = errors.New("lbfgs: objective failure")

	// ErrNumeric indicates required arithmetic is not representable.
	// Includes unrepresentable range, required nonzero sign or nonpositive history scale.
	ErrNumeric = errors.New("lbfgs: numeric range")

	// ErrDescent indicates the computed direction has nonnegative derivative.
	// The solver does not silently restart its history.
	// Inspect coordinate conditioning; a computed zero is not a successful gradient test.
	ErrDescent = errors.New("lbfgs: no descent direction")

	// ErrLineSearch indicates no acceptable representable step is found.
	// Includes the local trial budget, step cap and an unrepresentable distinct interior point.
	// A failed search does not authorize use of its last candidate or automatic cap expansion.
	ErrLineSearch = errors.New("lbfgs: step search failed")

	// ErrEvaluations indicates the total callback budget prevents another probe.
	// This takes priority over the local trial limit.
	ErrEvaluations = errors.New("lbfgs: evaluation budget exhausted")

	// ErrIterations indicates the accepted-step budget is exhausted.
	// Stationarity is checked before this limit.
	// Raising the budget is an explicit caller decision and starts a fresh solve.
	ErrIterations = errors.New("lbfgs: iteration budget exhausted")

	// ErrNilResult indicates a nil or uninitialized result is accessed.
	// Vector accessors never expose internal storage.
	ErrNilResult = errors.New("lbfgs: nil result")
)
