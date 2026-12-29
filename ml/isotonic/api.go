// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import "context"

// Fit constructs the unique weighted least-squares isotonic fit at observed knots.
// Equal fractions are merged into maximal plateaus without rounding.
// Implementation: validate, stably order indices, aggregate and pool, verify, copy.
// Inputs: ctx must be nonnil; rows are borrowed read-only until return.
// Returns: an immutable compact model, or nil on every error.
// Errors: admission and row errors, context cancellation, ErrInvariant.
// Determinism: score then original index; exact cross-product comparisons.
// Complexity: O(n log n) time and O(n) workspace, O(B) retained space.
// AI-Hints: never fit using held-out labels or rounded-frequency comparisons.
func Fit(ctx context.Context, rows []Observation) (*FitResult, error) {
	totals, err := validateRows(ctx, rows)
	if err != nil {
		return nil, err
	}
	order, err := orderRows(ctx, rows)
	if err != nil {
		return nil, err
	}
	stack, knots, err := pool(ctx, rows, order)
	if err != nil {
		return nil, err
	}
	totals.Knots = knots
	if err = validateBlocks(ctx, stack, totals); err != nil {
		return nil, err
	}
	blocks := make([]Block, len(stack))
	for i, b := range stack {
		if err = poll(ctx, i); err != nil {
			return nil, err
		}
		blocks[i] = b
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return &FitResult{blocks: blocks}, nil
}

// Blocks returns a fresh copy of the maximal plateaus in ascending score order.
// Scalar fields are copied by value; callers own the returned slice.
// Errors: ErrNilResult for nil or uninitialized receivers, with nil output.
// Complexity: O(B) time and space. Concurrent readers are safe.
func (f *FitResult) Blocks() ([]Block, error) {
	if f == nil || len(f.blocks) == 0 {
		return nil, ErrNilResult
	}
	return append([]Block(nil), f.blocks...), nil
}

// Predict evaluates the frozen calibration map at a finite scalar score.
// Implementation: validate policies, locate plateau or gap, evaluate explicitly.
// Inputs: score is finite; both policy enumerations must be nonzero and known.
// Returns: a detached result with zero-based block indices, or nil on error.
// Errors: ErrNilResult, ErrPolicy, ErrNaNInf, ErrOutOfRange, in that order.
// Determinism: exact endpoint ordering and one rounding of rational interpolation.
// Complexity: O(log B) time plus bounded rational work, O(1) relative to B.
// Notes: safe for concurrent readers. No extrapolation or hidden clipping.
func (f *FitResult) Predict(score float64, mode Interpolation, outside Boundary) (*PredictionResult, error) {
	if f == nil || len(f.blocks) == 0 {
		return nil, ErrNilResult
	}
	if err := validatePrediction(score, mode, outside); err != nil {
		return nil, err
	}
	return predict(f.blocks, score, mode, outside)
}
