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
	// A descriptor preserves the original alignment; Fit still owns every admission gate.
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
//   - Time O(1+rows*(cols+Rounds*Depth)), Space O(1+rows) including outputs.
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
	// Only an admitted model and complete finite batch reach the shared traversal.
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
//   - Time O(1+rows*(cols+Rounds*Depth)), Space O(1+rows).
//
// Notes:
//   - The zero Model returns ErrModel after context admission.
//
// AI-Hints:
//   - Batch only rows from the same feature schema; this method does not train.
func (m Model) Predict(ctx context.Context, x []float64, rows int) (*PredictionResult, error) {
	// Keep method syntax and package syntax on the same validation path.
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
	// One row is an explicit request, even when the feature buffer is empty.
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
	// A failed canonical prediction must not be mistaken for a probability of zero.
	result, err := m.PredictRow(ctx, row)
	if err != nil {
		return 0, err
	}
	// Successful one-row admission guarantees exactly one probability.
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
	count, present := m.NodeCount(round)
	// Capacity is a reservation, not an observable node count.
	if !present || preorder < 0 || preorder >= count {
		return Cut{}, false
	}
	// The admitted coordinates identify a scalar copy, never a mutable tree view.
	return m.state.trees[round][preorder].cut, true
}

// FeatureCount returns the number of feature columns frozen by Fit.
// It lets a consumer check its schema without retaining the borrowed training data.
// Implementation:
//   - Check the model handle, then read the immutable feature count.
//
// Behavior highlights:
//   - Zero denotes an unfitted handle; a fitted model always has positive width.
//
// Inputs:
//   - m: a fitted or zero Model value.
//
// Returns:
//   - int: the trained column count, or zero for the zero Model.
//
// Errors:
//   - None; this is a metadata query, not prediction admission.
//
// Determinism:
//   - The count is frozen at training and independent of caller diagnostics.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Concurrent reads through shared Model handles are safe.
//
// AI-Hints:
//   - Matching width does not establish matching column semantics or units.
func (m Model) FeatureCount() int {
	// A zero handle has no training schema to inspect.
	if m.state == nil {
		return 0
	}
	// Read the private schema instead of inferring width from a held-out batch.
	return m.state.cols
}

// RoundCount returns the number of completed, immutable boosting trees.
// Unlike the length of FitResult.TreeNodes, this count cannot be changed by a caller.
// Implementation:
//   - Check the handle and return the length of the retained tree descriptors.
//
// Behavior highlights:
//   - A fitted model has exactly Plan.Rounds trees, including single-leaf trees.
//
// Inputs:
//   - m: a fitted or zero Model value.
//
// Returns:
//   - int: the number of existing rounds, or zero for the zero Model.
//
// Errors:
//   - None; invalid handles have no rounds.
//
// Determinism:
//   - Frozen at successful Fit; independent of subsequent predictions.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Concurrent reads are safe; no tree or diagnostic slices are exposed.
//
// AI-Hints:
//   - Do not interpret this count as an early-stopping decision.
func (m Model) RoundCount() int {
	// An unfitted model cannot contain completed boosting rounds.
	if m.state == nil {
		return 0
	}
	// Tree descriptors belong exclusively to the immutable ensemble.
	return len(m.state.trees)
}

// NodeCount returns the actual number of preorder nodes in one fitted tree.
// A structural audit can use it with Node without consulting mutable FitResult fields.
// Implementation:
//   - Admit the zero-based round against the immutable round count.
//   - Read the selected tree's length, not its reserved capacity.
//
// Behavior highlights:
//   - Every existing tree has at least one node, even without an admitted split.
//
// Inputs:
//   - round: zero-based boosting round; negative or absent indices are allowed queries.
//
// Returns:
//   - count, true for an existing tree; zero, false for a zero model or absent round.
//
// Errors:
//   - None; absence is reported by the presence flag.
//
// Determinism:
//   - Existing round indices and actual node counts never change after Fit.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - This metadata query is safe during concurrent Predict and Node calls.
//
// AI-Hints:
//   - Use the actual count, not the depth-derived upper bound, for preorder inspection.
func (m Model) NodeCount(round int) (int, bool) {
	// Reuse the zero-safe immutable round count for index admission.
	if round < 0 || round >= m.RoundCount() {
		return 0, false
	}
	// Length excludes unpopulated capacity reserved by the resource policy.
	return len(m.state.trees[round]), true
}
