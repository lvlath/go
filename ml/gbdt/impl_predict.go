// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt evaluates immutable tree ensembles on finite feature rows.
// This file shares one traversal between training updates and inference.
package gbdt

import "context"

// advance is the only tree traversal and margin update in Fit and Predict.
// Internal nodes store a right offset; their left child immediately follows.
// Implementation: follow the raw observed cut at each internal node, then add
// exactly one scaled leaf weight to the previous margin.
// Inputs: admitted finite row, finite z, explicit rate and a complete private tree.
// Returns: updated finite margin, or zero with ErrNumeric.
// Errors: ErrNumeric when the new margin is nonfinite.
// Determinism: preorder offsets and exact <= comparison, with equality left.
// Complexity: Time O(D), Space O(1); no mutation or allocation.
// Notes: only internally fitted trees can reach this traversal; their indices are valid.
// AI-Hints: use the observed threshold, not a recomputed bin or a rounded probability.
func advance(z, rate float64, tree []node, row []float64) (float64, error) {
	// Every fitted tree begins at its root; internal nodes always have both children.
	index := 0
	for {
		// Borrow a scalar node from immutable storage; no mutable cursor is shared.
		n := tree[index]
		if n.cut.Leaf {
			// Exactly one shrinkage multiplication is applied per terminal path.
			z += rate * n.cut.Weight
			if !finite(z) {
				return 0, ErrNumeric
			}
			return z, nil
		}
		// Equality is deliberately left; this matches the training code boundary.
		if row[n.cut.Feature] <= n.cut.Threshold {
			index++
		} else {
			index = n.right
		}
	}
}

// predict evaluates independent rows against a frozen ensemble.
// Implementation: allocate detached outputs, traverse rounds in order, and poll before return.
// Inputs: active ctx, admitted immutable ensemble m, complete finite x and row count.
// Returns: independently owned margin/probability slices, including non-nil empty slices.
// Errors: ctx.Err() or ErrNumeric; no prefix is returned on interruption.
// Determinism: original row order, then ascending boosting rounds for each row.
// Complexity: Time O(1+rows*T*D), Space O(1+rows); input validation is outside this kernel.
// Notes: only read-only model state is shared across concurrent predictions.
// AI-Hints: do not cache mutable per-row traversal state in the shared model.
func predict(ctx context.Context, m *ensemble, x []float64, rows int) (*PredictionResult, error) {
	// Reserve independent output buffers only after complete public admission.
	out := &PredictionResult{Margin: make([]float64, rows), Probability: make([]float64, rows)}
	for i := range out.Margin {
		if err := poll(ctx, i); err != nil {
			return nil, err
		}
		// Each row starts from the same frozen prior; no preceding row affects it.
		z := m.baseMargin
		row := x[i*m.cols : (i+1)*m.cols]
		for j, tree := range m.trees {
			// A single row can still have many rounds; poll inside its replay as well.
			if err := poll(ctx, j); err != nil {
				return nil, err
			}
			var err error
			z, err = advance(z, m.learnRate, tree, row)
			if err != nil {
				return nil, err
			}
		}
		// The raw margin remains useful even when its sigmoid rounds to an endpoint.
		out.Margin[i] = z
		out.Probability[i], _ = sigmoidPair(z)
	}
	// Final cancellation checkpoint: no caller receives a partially filled batch.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}
