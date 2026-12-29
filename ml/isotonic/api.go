// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic defines the canonical calibration and prediction boundaries.
// This file validates, delegates and publishes without introducing alternative mathematics.
package isotonic

import "context"

// Fit constructs the unique weighted least-squares isotonic fit at observed knots.
// It represents maximal constant plateaus by their exact binary sufficient statistics.
//
// Implementation:
//   - Stage 1: Admit the context, row count, byte budget and original-order observations.
//   - Stage 2: Stably merge-sort indices, group equal scores and pool exact adjacent violations.
//   - Stage 3: Verify all block totals, boundaries and fractions; publish a compact copy.
//
// Behavior highlights:
//   - Equal scores form one knot before pooling; equal exact fractions merge even without a violation of weak monotonicity.
//   - Both signs of zero share a knot; other finite scores remain unchanged.
//
// Inputs:
//   - ctx: non-nil active context; cancellation is checked during each phase.
//   - rows: read-only binary observations; 1..1,000,000 rows, total Count at most 2^53.
//
// Returns:
//   - *FitResult: immutable, independently owned maximal plateaus, or nil on any error.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrEmpty, ErrResource: admission in that order.
//   - ErrNaNInf, ErrLabel, ErrWeight, ErrResource: per-row validation in that order.
//   - ErrInvariant: inconsistent private ordering, stack or publication statistics.
//   - ctx.Err(): cancellation during processing, copying or final admission.
//
// Determinism:
//   - Sort by score then original index; compare unsigned 128-bit cross-products exactly.
//
// Complexity:
//   - Time O(n log n), Space O(n) working payload; O(B) retained blocks.
//
// Notes:
//   - Do not mutate rows during Fit. After return no input or workspace is retained.
//   - Single-class data and a one-plateau result are valid; neither implies useful ranking.
//
// AI-Hints:
//   - Never decide pooling from rounded probabilities or fit on the final evaluation cohort.
//   - Count is integer multiplicity, not arbitrary importance or evidence of independence.
func Fit(ctx context.Context, rows []Observation) (*FitResult, error) {
	// Admit every input and accumulate independent totals before allocating workspace.
	totals, err := validateRows(ctx, rows)
	if err != nil {
		return nil, err
	}

	// Sort only indices so the caller's rows and their signed-zero bits remain intact.
	order, err := orderRows(ctx, rows)
	if err != nil {
		return nil, err
	}

	// Consume equal-score groups and pool their adjacent violations in one pass.
	stack, knots, err := pool(ctx, rows, order)
	if err != nil {
		return nil, err
	}

	// Check conservation against pre-pooling totals, including the number of unique knots.
	totals.Knots = knots
	if err = validateBlocks(ctx, stack, totals); err != nil {
		return nil, err
	}

	// Allocate exactly B elements; a reslice would retain the n-element stack.
	blocks := make([]Block, len(stack))
	for i, b := range stack {
		if err = poll(ctx, i); err != nil {
			return nil, err
		}
		blocks[i] = b // All Block fields are scalar values, so the copy is detached.
	}

	// The final context check is the commit boundary; errors never expose a partial model.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return &FitResult{blocks: blocks}, nil
}

// Blocks returns a detached copy of the maximal fitted plateaus in score order.
// It exposes exact frequencies and support counts without granting access to model storage.
//
// Implementation:
//   - Stage 1: Reject a nil or uninitialized receiver.
//   - Stage 2: Copy the private slice of scalar blocks into independent storage.
//   - Stage 3: Return the complete copy in original fitted order.
//
// Behavior highlights:
//   - Repeated calls never share writable backing arrays with one another or the model.
//
// Inputs:
//   - f: a successfully fitted model; a non-nil zero value is not initialized.
//
// Returns:
//   - []Block: caller-owned copy, length B>=1; nil on error.
//
// Errors:
//   - ErrNilResult: nil receiver or zero-value model.
//
// Determinism:
//   - Ascending inclusive endpoints and strictly increasing exact frequencies.
//
// Complexity:
//   - Time O(B), Space O(B) for the returned slice.
//
// Notes:
//   - Concurrent readers are safe. Mutating the returned blocks cannot affect Predict.
//
// AI-Hints:
//   - Do not call Blocks per prediction: Predict already searches private blocks in O(log B).
func (f *FitResult) Blocks() ([]Block, error) {
	if f == nil || len(f.blocks) == 0 {
		return nil, ErrNilResult
	}
	return append([]Block(nil), f.blocks...), nil
}

// Predict evaluates a finite score against the frozen calibration map.
// Both policies are explicit; the result preserves the plateau or gap provenance.
//
// Implementation:
//   - Stage 1: Check receiver, policies and score finiteness, in that order.
//   - Stage 2: Apply the boundary policy or binary-search inclusive high endpoints.
//   - Stage 3: Evaluate the plateau or strict gap and return detached diagnostics.
//
// Behavior highlights:
//   - A plateau includes all coordinates between its endpoints; strict gaps return two indices.
//   - Linear uses exact rational endpoints and fractions, rounding only the final probability.
//
// Inputs:
//   - score: finite scalar in the same ordering coordinate as calibration scores.
//   - mode: StepLeft or Linear; the zero value is invalid even at a fitted knot.
//   - outside: Reject or Clamp; the zero value is invalid even inside the domain.
//
// Returns:
//   - *PredictionResult: probability in [0,1], supporting block indices and Outside flag; nil on error.
//
// Errors:
//   - ErrNilResult, ErrPolicy, ErrNaNInf, ErrOutOfRange: in that order.
//
// Determinism:
//   - First block with High>=score; exact rational rounding in strict linear gaps.
//
// Complexity:
//   - Time O(log B) plus bounded rational work; Space O(1) relative to B.
//
// Notes:
//   - Read-only concurrent calls are safe. There is no slope extrapolation or hidden clipping.
//
// AI-Hints:
//   - Never discard Outside when monitoring distribution shift or use indices from a different fit.
//   - An exact zero or one is valid, including for strict log-loss evaluation.
func (f *FitResult) Predict(score float64, mode Interpolation, outside Boundary) (*PredictionResult, error) {
	// A non-nil zero result is intentionally distinct from a successful model.
	if f == nil || len(f.blocks) == 0 {
		return nil, ErrNilResult
	}
	// Policy checks precede score/domain checks even where both policies give the same number.
	if err := validatePrediction(score, mode, outside); err != nil {
		return nil, err
	}
	return predict(f.blocks, score, mode, outside)
}

// PredictStepLeft evaluates the immutable map with explicit left-step interpolation.
// It preserves both supporting indices and the caller's chosen boundary policy.
//
// Implementation:
//   - Stage 1: Select StepLeft; leave boundary policy unchanged.
//   - Stage 2: Delegate validation, lookup and probability evaluation to Predict.
//   - Stage 3: Return its complete result and error without projection.
//
// Behavior highlights:
//   - Uses the left frequency only inside strict gaps, never at the right endpoint.
//
// Inputs:
//   - score: finite score in the original coordinate; outside: Reject or Clamp.
//
// Returns:
//   - *PredictionResult: same artifact as Predict(score, StepLeft, outside).
//
// Errors:
//   - Exactly the categories and precedence of Predict with StepLeft.
//
// Determinism:
//   - Identical supporting indices and probability bits to the canonical call.
//
// Complexity:
//   - Time O(log B), Space O(1), including the detached result.
//
// Notes:
//   - Nil and zero receivers are rejected; no mutable prediction mode is stored.
//
// AI-Hints:
//   - Do not use a left step as an implicit fallback after a rejected linear prediction.
func (f *FitResult) PredictStepLeft(score float64, outside Boundary) (*PredictionResult, error) {
	return f.Predict(score, StepLeft, outside)
}

// PredictLinear evaluates the immutable map with exact rational gap interpolation.
// It leaves boundary admission explicit and preserves all prediction diagnostics.
//
// Implementation:
//   - Stage 1: Select Linear without modifying the supplied boundary policy.
//   - Stage 2: Delegate to Predict, including its plateau and boundary fast paths.
//   - Stage 3: Return the canonical rounded probability and supporting indices.
//
// Behavior highlights:
//   - Only a strict gap requires rational interpolation; plateau and clamp paths use a single division.
//
// Inputs:
//   - score: finite scalar; outside: explicitly Reject or Clamp.
//
// Returns:
//   - *PredictionResult: same artifact as Predict(score, Linear, outside).
//
// Errors:
//   - Exactly the categories and precedence of Predict with Linear.
//
// Determinism:
//   - Identical supporting indices and probability bits to the canonical call.
//
// Complexity:
//   - Time O(log B) plus bounded rational work, Space O(1) relative to B.
//
// Notes:
//   - Safe for concurrent readers; nil and zero receivers are rejected.
//
// AI-Hints:
//   - Choose the interpolation/boundary pair before held-out labels are inspected.
func (f *FitResult) PredictLinear(score float64, outside Boundary) (*PredictionResult, error) {
	return f.Predict(score, Linear, outside)
}
