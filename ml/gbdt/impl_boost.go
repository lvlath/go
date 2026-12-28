// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt trains binary logistic ensembles in sequential boosting rounds.
// This file owns stable derivatives, mean loss, and transactional publication.
package gbdt

import (
	"context"
	"fmt"
	"math"
)

// sigmoidPair evaluates both tails from the same safe exponential.
// It never obtains the small tail by subtracting a rounded probability from one.
// Inputs are finite logits; both outputs are in [0,1]. Time/space O(1).
// The exponential argument is nonpositive, so overflow is impossible.
func sigmoidPair(z float64) (float64, float64) {
	e := math.Exp(-math.Abs(z))
	den := 1 + e
	if z >= 0 {
		return 1 / den, e / den
	}
	return e / den, 1 / den
}

// derivatives refreshes all gradient and Hessian cells at the previous round margin.
// Time O(n), Space O(1) beyond the provided buffers; cancellation discards the fit.
// AI-Hints: p-1 and p*(1-p) destroy a positive-class tail near z=40.
func derivatives(ctx context.Context, margins []float64, y []uint8, g, h []float64) error {
	for i, z := range margins {
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Evaluate both tails from one exponential, independently rounded.
		p, q := sigmoidPair(z)
		g[i] = p
		if y[i] == positiveLabel {
			// The negative tail survives even when p rounds to one.
			g[i] = -q
		}
		// Both classes use the same nonnegative curvature.
		h[i] = p * q
		if !finite(g[i]) || !finite(h[i]) {
			return ErrNumeric
		}
	}
	return nil
}

// meanLoss uses label-directed softplus rather than log of a rounded probability.
// It sums in source order with compensation, without the leaf penalty.
// Time O(n), Space O(1); a nonfinite total is ErrNumeric, not a partial loss.
func meanLoss(ctx context.Context, margins []float64, y []uint8) (float64, error) {
	var sum compensated
	for i, z := range margins {
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		if y[i] == positiveLabel {
			z = -z
		}
		// Stable softplus avoids both exp overflow and log(0) at saturated probabilities.
		sum.add(max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
	}
	loss := sum.value() / float64(len(margins))
	if !finite(loss) {
		return 0, ErrNumeric
	}
	return loss, nil
}

// fit owns all temporary state until the final cancellation check succeeds.
// Implementation:
//   - Stage 1: prepare train-only bins and initialize the class-frequency logit.
//   - Stage 2: reuse derivative/partition/histogram storage for exactly Rounds trees.
//   - Stage 3: replay every accepted tree, record unpenalized loss, and publish atomically.
//
// Complexity: Time O(d*n*log(n)+T*(n*d*D+2^D*d*B)),
// Space O(nd+n+dB+T*2^D), including the retained tree reservations.
// AI-Hints: do not use bin codes for margin updates or select a favorable round by loss.
func fit(ctx context.Context, d Data, p Plan, l layout) (*FitResult, error) {
	bins, err := prepareBins(ctx, d, p, l)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	// Both class counts are positive, so the class-frequency logit is finite.
	base := math.Log(float64(l.ones) / float64(d.Rows-l.ones))
	margins := make([]float64, d.Rows)
	rows := make([]int, d.Rows)
	// Allocate reusable workspace once, after the complete byte budget was admitted.
	b := treeBuilder{
		ctx: ctx, p: p, n: d.Rows, bins: bins,
		g: make([]float64, d.Rows), h: make([]float64, d.Rows),
		hist: make([]stats, l.bins), suffix: make([]totals, l.bins),
		scratch: make([]int, d.Rows),
	}
	state := &ensemble{trees: make([][]node, p.Rounds), cols: d.Cols, maxCells: p.MaxCells, baseMargin: base, learnRate: p.LearnRate}
	// Diagnostics do not alias state.trees; all state remains private until success.
	out := &FitResult{Model: Model{state: state}, Loss: make([]float64, p.Rounds+1), TreeNodes: make([]int, p.Rounds)}
	for i := range margins {
		if err = poll(ctx, i); err != nil {
			return nil, err
		}
		margins[i] = base
	}
	// The first trace entry describes the intercept-only model.
	out.Loss[0], err = meanLoss(ctx, margins, d.Y)
	if err != nil {
		return nil, err
	}
	for round := range state.trees {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		if err = derivatives(ctx, margins, d.Y, b.g, b.h); err != nil {
			return nil, err
		}
		// Each tree starts from original row order, not the prior tree's partition.
		for i := range rows {
			if err = poll(ctx, i); err != nil {
				return nil, err
			}
			rows[i] = i
		}
		// Reserve the admitted worst-case capacity; never trim the requested depth.
		b.tree = make([]node, 0, l.nodes)
		if err = b.grow(rows, 0); err != nil {
			return nil, fmt.Errorf("round %d: %w", round, err)
		}
		// Commit only to the still-private ensemble. Each round owns a separate backing array.
		state.trees[round] = b.tree
		out.TreeNodes[round] = len(b.tree)
		for i := range margins {
			if err = poll(ctx, i); err != nil {
				return nil, err
			}
			// Replay the same raw-value path used by Predict, including exact equality.
			margins[i], err = advance(margins[i], p.LearnRate, b.tree, d.X[i*d.Cols:(i+1)*d.Cols])
			if err != nil {
				return nil, fmt.Errorf("round %d: %w", round, err)
			}
		}
		// Keep the actual loss even when this Newton round increases it.
		out.Loss[round+1], err = meanLoss(ctx, margins, d.Y)
		if err != nil {
			return nil, err
		}
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	// All rounds and diagnostics are now complete; no scratch escapes.
	return out, nil
}
