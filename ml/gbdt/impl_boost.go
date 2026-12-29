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
// Implementation: evaluate exp(-abs(z)), then place the small and large tails
// according to the sign of z, using one positive denominator.
// Inputs: z, a finite raw logit, not a rounded probability.
// Returns: sigmoid(z), sigmoid(-z), each in [0,1].
// Errors: none on the admitted finite domain; the exponential cannot overflow.
// Determinism: one exponential and two divisions in the fixed sign branch.
// Complexity: Time O(1), Space O(1).
// Notes: the small tail may underflow at sufficiently extreme finite margins.
// AI-Hints: never compute either tail as one minus the other rounded output.
func sigmoidPair(z float64) (float64, float64) {
	// The exponent is nonpositive, including at the largest finite margin.
	e := math.Exp(-math.Abs(z))
	// The denominator remains in [1,2] even when the small tail rounds to zero.
	den := 1 + e
	// The sign decides which class receives the large and small sigmoid tails.
	if z >= 0 {
		return 1 / den, e / den
	}
	return e / den, 1 / den
}

// derivatives refreshes all gradient and Hessian cells at the previous round margin.
// Both vectors describe one frozen margin snapshot, before any node is grown.
// Implementation: poll in original row order; compute both sigmoid tails, select
// the signed gradient by label, and verify the gradient and shared curvature.
// Inputs: active ctx; equally sized admitted margins, binary y and private g/h buffers.
// Returns: nil after refreshing all derivatives; error leaves only private scratch.
// Errors: ctx.Err() or ErrNumeric for a nonfinite derivative.
// Determinism: each original index is written once; no tree update occurs here.
// Complexity: Time O(n), Space O(1) beyond the provided buffers.
// Notes: cancellation discards the entire fit, not just the current round.
// AI-Hints: p-1 and p*(1-p) destroy a positive-class tail near z=40.
func derivatives(ctx context.Context, margins []float64, y []uint8, g, h []float64) error {
	// Visit the original indices rather than the previous tree's partition order.
	for i, z := range margins {
		// Poll before the next bounded block of derivative calculations.
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Evaluate both tails from one exponential, independently rounded.
		p, q := sigmoidPair(z)
		// Negative-class derivative equals the positive sigmoid tail.
		g[i] = p
		if y[i] == positiveLabel {
			// The negative tail survives even when p rounds to one.
			g[i] = -q
		}
		// Both classes use the same nonnegative curvature.
		h[i] = p * q
		// No nonfinite derivative may enter a parent or histogram accumulator.
		if !finite(g[i]) || !finite(h[i]) {
			return ErrNumeric
		}
	}
	return nil
}

// meanLoss uses label-directed softplus rather than log of a rounded probability.
// It sums in source order with compensation, without the leaf penalty.
// Implementation: orient each margin toward its label-specific loss, accumulate
// stable softplus terms with Neumaier compensation, then divide once by n.
// Inputs: active ctx, nonempty finite margins and aligned admitted binary labels.
// Returns: mean unpenalized log loss in natural-log units, zero with error otherwise.
// Errors: ctx.Err(); ErrNumeric for a nonfinite accumulated/published loss.
// Determinism: original row order; one rounded softplus per row, no lambda term.
// Complexity: Time O(n), Space O(1).
// Notes: the contract rejects nonfinite totals rather than replacing them with a partial loss.
// AI-Hints: do not reconstruct log loss from probabilities rounded to zero or one.
func meanLoss(ctx context.Context, margins []float64, y []uint8) (float64, error) {
	// Keep one compensated accumulator for the entire original-order sample.
	var sum compensated
	for i, z := range margins {
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		// Positive labels use softplus(-z); negative labels use softplus(z).
		if y[i] == positiveLabel {
			z = -z
		}
		// Stable softplus avoids both exp overflow and log(0) at saturated probabilities.
		sum.add(max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
	}
	// Divide only after the complete compensated sum, with the admitted nonzero count.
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
// Behavior highlights: quantile preparation runs once; gradients are frozen per
// round; every tree is replayed by the same raw-feature traversal as Predict.
// Inputs: admitted d and p, l containing positive class count and checked capacities.
// Returns: the complete immutable ensemble plus detached loss/node diagnostics.
// Errors: ctx.Err(), ErrNumeric from the numerical stages; nil result on failure.
// Determinism: original row order within each pass, ascending rounds and preorder nodes.
// Complexity: Time O(d*n*log(n)+T*(n*d*D+2^D*d*B)),
// Space O(nd+n+dB+T*2^D), including the retained tree reservations.
// Notes: no scratch or input references survive in the returned ensemble.
// AI-Hints: do not use bin codes for margin updates or select a favorable round by loss.
func fit(ctx context.Context, d Data, p Plan, l layout) (*FitResult, error) {
	// Stage 1: learn all candidate borders strictly from the admitted training sample.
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
	// Stage 2: grow exactly the requested number of trees with frozen per-round derivatives.
	for round := range state.trees {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		// Refresh derivatives before any leaf changes a row's current margin.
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
		// Replay the complete current tree in original row order, not leaf-build order.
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
	// Stage 3: publication is the only point at which a complete artifact can escape.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	// All rounds and diagnostics are now complete; no scratch escapes.
	return out, nil
}
