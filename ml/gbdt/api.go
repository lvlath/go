// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt defines the canonical training, prediction, and inspection boundaries.
// This file provides convenience facades without an alternative numerical path.
package gbdt

import "context"

// Fit trains a deterministic second-order histogram binary logistic ensemble.
// Training alone determines quantile candidates and all accepted tree nodes.
// Implementation:
//   - Stage 1: validate context, plan, shape, budgets, features, and labels.
//   - Stage 2: encode training columns and grow each tree from stable row indices.
//   - Stage 3: replay leaves, record mean loss, and publish after a final context poll.
//
// Behavior highlights:
//   - Strict gain admission, stable partition, and exactly p.Rounds trees.
//
// Inputs:
//   - ctx: non-nil active context; one column sort is not interruptible.
//   - d: finite row-major sample with both binary classes, borrowed read-only.
//   - p: fully specified numerical, structural, and resource policy; no defaults.
//
// Returns:
//   - *FitResult: immutable model and detached loss/node diagnostics; nil on error.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrPlan, ErrShape, ErrBudget, ErrValue, ErrClass:
//     admission in that order, with cancellation also checked during work.
//   - ErrNumeric: nonfinite training arithmetic, with no partial result.
//
// Determinism:
//   - Ascending row and feature indices, exact gain comparison, left before right.
//
// Complexity:
//   - Time O(d*n*log(n)+T*(n*d*D+2^D*d*B)), Space O(nd+n+dB+T*2^D).
//
// Notes:
//   - Input mutation during the call is unsupported; no input buffer is retained.
//   - Loss is unpenalized and need not decrease after an undamped Newton step.
//
// AI-Hints:
//   - Never fit quantiles on validation/test data or treat missing outcomes as zeros.
//   - Do not confuse per-leaf Lambda with regularization of a mean-loss linear model.
func Fit(ctx context.Context, d Data, p Plan) (*FitResult, error) {
	// Admit the complete requested payload before the numerical kernel allocates it.
	layout, err := validateFit(ctx, d, p)
	if err != nil {
		return nil, err
	}
	// Delegate every training path to the same transactional kernel.
	return fit(ctx, d, p, layout)
}

// FitRows trains from flat features and aligned labels without constructing Data manually.
// The label count determines the row count; no samples are copied or reshaped.
// Implementation:
//   - Stage 1: assemble a borrowed Data descriptor using len(y) and cols.
//   - Stage 2: delegate all admission and mathematical work to Fit.
//   - Stage 3: return the unchanged canonical result and error.
//
// Behavior highlights:
//   - No hidden plan defaults; len(x) must equal len(y)*cols exactly.
//
// Inputs:
//   - ctx: non-nil active context.
//   - x: borrowed finite row-major feature cells, in training feature order.
//   - y: borrowed mature binary labels containing both classes.
//   - cols: positive number of features per row; p: explicit Plan.
//
// Returns:
//   - *FitResult: complete model and diagnostics, nil on failure.
//
// Errors:
//   - Identical categories and precedence to Fit with Rows=len(y).
//
// Determinism:
//   - Identical to Fit; the descriptor does not change row order.
//
// Complexity:
//   - O(1) wrapper overhead; total time and space equal Fit.
//
// Notes:
//   - No slice copying or caller-owned mutation is performed by the wrapper.
//
// AI-Hints:
//   - Do not pass labels from a different temporal window or infer cols by truncation.
func FitRows(ctx context.Context, x []float64, y []uint8, cols int, p Plan) (*FitResult, error) {
	return Fit(ctx, Data{Rows: len(y), Cols: cols, X: x, Y: y}, p)
}

// Predict computes margins and probabilities using only stored tree thresholds.
// It does not rebuild bins, update model state, or apply a classification cutoff.
// Implementation:
//   - Stage 1: admit context, model, shape, stored budget, and finite features.
//   - Stage 2: traverse all fitted trees in order for each requested row.
//   - Stage 3: compute probabilities and check cancellation before publication.
//
// Behavior highlights:
//   - Equality goes left; finite values outside the training range are accepted.
//
// Inputs:
//   - ctx: active non-nil context; model: successfully fitted immutable handle.
//   - x: borrowed finite row-major cells in training feature order.
//   - rows: nonnegative row count; len(x) must equal rows times training Cols.
//
// Returns:
//   - *PredictionResult: two independent caller-owned slices, non-nil even when empty.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrModel, ErrShape, ErrBudget, ErrValue during admission.
//   - ErrNumeric if an accumulated margin is nonfinite; all failures return nil.
//
// Determinism:
//   - Original row order, ascending rounds, and the same traversal as Fit.
//
// Complexity:
//   - Time O(rows*(cols+Rounds*Depth)), Space O(rows) including outputs.
//
// Notes:
//   - Independent read-only queries are concurrent-safe; no input or output alias is retained.
//
// AI-Hints:
//   - Preserve training feature order and retain the margin for saturated probabilities.
func Predict(ctx context.Context, model Model, x []float64, rows int) (*PredictionResult, error) {
	// Validate every feature, even when no fitted tree uses its column.
	if err := validatePredict(ctx, model, x, rows); err != nil {
		return nil, err
	}
	return predict(ctx, model.state, x, rows)
}

// Predict applies this model to a batch using the canonical prediction boundary.
// It is method syntax for Predict(ctx, m, x, rows), not a different scoring mode.
// Implementation:
//   - Stage 1: forward the explicit row count and borrowed feature buffer.
//   - Stage 2: delegate admission and traversal to Predict.
//   - Stage 3: return the same complete result or error.
//
// Behavior highlights:
//   - The fitted MaxCells limit still applies.
//
// Inputs:
//   - ctx: active non-nil context; x: finite row-major cells; rows: nonnegative count.
//
// Returns:
//   - *PredictionResult: detached margins and probabilities, nil on error.
//
// Errors:
//   - Same categories and precedence as the package-level Predict.
//
// Determinism:
//   - Same row and round order as Predict.
//
// Complexity:
//   - Time O(rows*(cols+Rounds*Depth)), Space O(rows).
//
// Notes:
//   - The zero Model returns ErrModel after context admission.
//
// AI-Hints:
//   - Batch only rows from the same feature schema; this method does not train.
func (m Model) Predict(ctx context.Context, x []float64, rows int) (*PredictionResult, error) {
	return Predict(ctx, m, x, rows)
}

// PredictRow scores one observation while preserving both canonical outputs.
// It avoids manual row-count arguments in online or replay adapters.
// Implementation:
//   - Stage 1: select exactly one row, without inferring dimensions.
//   - Stage 2: delegate to Predict with rows=1.
//   - Stage 3: return the complete one-row prediction or nil on error.
//
// Behavior highlights:
//   - Even an empty row is an invalid shape for a fitted model.
//
// Inputs:
//   - ctx: active non-nil context; row: borrowed finite values in training order.
//
// Returns:
//   - *PredictionResult: Margin and Probability each have length one on success.
//
// Errors:
//   - Same categories and precedence as Predict with rows=1.
//
// Determinism:
//   - Exactly the same thresholds, rounds, and arithmetic as a batch row.
//
// Complexity:
//   - Time O(cols+Rounds*Depth), Space O(1) for the one-row result.
//
// Notes:
//   - A zero model is invalid; the method does not change shared state.
//
// AI-Hints:
//   - Use the batch facade for many rows to avoid repeated output allocations.
func (m Model) PredictRow(ctx context.Context, row []float64) (*PredictionResult, error) {
	return Predict(ctx, m, row, 1)
}

// PredictProbability projects one row's probability from the canonical prediction.
// It deliberately discards the margin for consumers that need only a probability.
// Implementation:
//   - Stage 1: call PredictRow, preserving its full admission policy.
//   - Stage 2: propagate failures before reading the output slice.
//   - Stage 3: return the first probability from the successful one-row result.
//
// Behavior highlights:
//   - Zero and one are legal rounded probabilities; neither denotes an error.
//
// Inputs:
//   - ctx: active non-nil context; row: borrowed finite values in training order.
//
// Returns:
//   - float64: probability in [0,1] on success; zero with a non-nil error otherwise.
//
// Errors:
//   - Same categories and precedence as PredictRow.
//
// Determinism:
//   - Identical to the probability at the corresponding row of Predict.
//
// Complexity:
//   - Time O(cols+Rounds*Depth), Space O(1), including the discarded margin.
//
// Notes:
//   - This projection is not a cutoff, calibration, or allocation-free fast path.
//
// AI-Hints:
//   - Always check the error; use PredictRow when stable log loss needs the margin.
func (m Model) PredictProbability(ctx context.Context, row []float64) (float64, error) {
	result, err := m.PredictRow(ctx, row)
	if err != nil {
		return 0, err
	}
	return result.Probability[0], nil
}

// Node returns a scalar snapshot of one fitted preorder node.
// It exposes neither a mutable node reference nor private traversal offsets.
// Implementation:
//   - Stage 1: check the model handle and zero-based round index.
//   - Stage 2: check the preorder index within that tree's actual node count.
//   - Stage 3: copy the node's public Cut, excluding its private child offset.
//
// Behavior highlights:
//   - The zero Model and every absent index return the same not-found result.
//
// Inputs:
//   - round: zero-based training stage; preorder: zero-based root-left-right position.
//
// Returns:
//   - Cut, true for an existing node; Cut{}, false otherwise.
//
// Errors:
//   - None; absence is expressed by false, never by an invented numeric sentinel.
//
// Determinism:
//   - Root, left subtree, right subtree; rounds in training order.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Safe for concurrent reads, including through copied Model handles.
//
// AI-Hints:
//   - A leaf's Weight is not yet multiplied by LearnRate; internal Weight is +0.
func (m Model) Node(round, preorder int) (Cut, bool) {
	// Never dereference the zero model or index a nonexistent tree.
	if m.state == nil || round < 0 || round >= len(m.state.trees) {
		return Cut{}, false
	}
	tree := m.state.trees[round]
	// Capacity is a reservation, not an observable node count.
	if preorder < 0 || preorder >= len(tree) {
		return Cut{}, false
	}
	return tree[preorder].cut, true
}
