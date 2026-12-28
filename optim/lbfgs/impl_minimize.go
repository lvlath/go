// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs orchestrates objective admission, accepted states and publication.
// This file is the sole owner of callback invocation and accepted-step accounting.
package lbfgs

import (
	"context"
	"errors"
	"math"
)

// evaluate admits exactly one objective invocation and validates its complete output.
// Every writable coordinate is poisoned, including when the buffer was used before.
//
// Implementation:
//   - Stage 1: fill gradient with NaN and poll cancellation before calling user code.
//   - Stage 2: increment the shared callback count once and preserve callback errors.
//   - Stage 3: check cancellation, finite objective, all gradient entries and infinity norm.
//
// Inputs: active ctx, fixed fn, disjoint equal-length x/g and a budget-admitted counter.
// Returns: finite objective and finite gradient infinity norm, or an error.
// Errors: ErrObjective plus callback cause/cancellation, ErrObjective+ErrNaNInf for
// nonfinite output, or ctx.Err() when cancellation wins after a successful callback.
// Determinism: ascending poison/validation scans, exactly one callback per invocation.
// Complexity: O(d) solver work plus caller work, O(1) extra space on success.
// AI-Hints: never clear gradient to zero, reuse stale entries, recover a callback panic,
// or validate callback output before preserving its own returned error.
func evaluate(ctx context.Context, fn Objective, x, g []float64, count *int) (float64, float64, error) {
	// Stage 1: poison every gradient entry so an omitted derivative is observable.
	for i := range g {
		if err := poll(ctx, i); err != nil {
			return 0, 0, err
		}
		g[i] = math.NaN()
	}
	// Cancellation during poisoning must not lead to a user invocation.
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	// Stage 2: count each actual attempt, even if the callback subsequently fails.
	(*count)++
	f, err := fn(ctx, x, g)
	if err != nil {
		// Preserve the callback failure first; retain cancellation as an additional cause.
		return 0, 0, errors.Join(ErrObjective, err, ctx.Err())
	}
	// Stage 3: a successful callback does not override observed cancellation.
	if err = ctx.Err(); err != nil {
		return 0, 0, err
	}
	// A nonfinite value is an objective contract failure, not a search rejection.
	if !finite(f) {
		return 0, 0, errors.Join(ErrObjective, ErrNaNInf)
	}
	// Scan the complete gradient and compute its stopping norm in the same pass.
	n, err := gradientNorm(ctx, g)
	return f, n, err
}

// gradientNorm validates every gradient coordinate and computes its infinity norm.
// The scan catches any NaN still present after poisoning, including the last entry.
//
// Implementation:
//   - Stage 1: poll cancellation and validate each coordinate before taking its absolute value.
//   - Stage 2: retain the maximum finite magnitude as the stopping statistic.
//
// Inputs:
//   - ctx: active context; g: caller-written gradient in private solver storage.
//
// Returns:
//   - Maximum absolute coordinate or error; no partially computed norm is usable on error.
//
// Errors:
//   - ErrObjective+ErrNaNInf for an unwritten/nonfinite coordinate; ctx.Err() on cancellation.
//
// Determinism:
//   - Scan in coordinate order; the first invalid coordinate terminates validation.
//
// Complexity:
//   - Time O(d), Space O(1).
//
// AI-Hints:
//   - Do not stop scanning just because the norm has exceeded GradInfTol: a later
//     unwritten derivative must still invalidate the entire objective evaluation.
func gradientNorm(ctx context.Context, g []float64) (float64, error) {
	var n float64
	for i, v := range g {
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		// Finite validation must precede Abs/Max; NaN is a failed callback contract.
		if !finite(v) {
			return 0, errors.Join(ErrObjective, ErrNaNInf)
		}
		n = math.Max(n, math.Abs(v))
	}
	return n, nil
}

// minimize executes the admitted optimization plan with transactional publication.
// Only accepted trials advance the state, and every failure discards the entire run.
//
// Implementation:
//   - Stage 1: copy start, evaluate it, and bypass history allocation on stationarity.
//   - Stage 2: prepare fixed-capacity history and seven independent working vectors.
//   - Stage 3: compute descent, search, validate correction, commit, then test the norm.
//   - Stage 4: poll once more and transfer the two committed vectors to Result.
//
// Behavior highlights:
//   - A line-search success is provisional until its curvature update succeeds.
//   - The infinity norm is computed and validated with the callback, then reused
//     at commit; no extra O(d) norm scan or redundant evaluation is needed.
//
// Inputs: fully validated ctx, start, Objective and Plan from the public facade.
// Returns: a detached converged Result, or nil with the originating error.
// Errors: all execution-time failures from callback, recursion, search and budgets.
// Determinism: accepted-state ordering, pair insertion before commit, gradient criterion
// before the next iteration gate, and final cancellation check before publication.
// Complexity:
//   - Ordinary Time O(d + m*d + sum((h+1+trials)*d + objective work)),
//     where h is the current retained count and m is the allocated capacity.
//   - The m*d initialization is absent on the stationary-start path.
//   - Space O(md) vector storage; exact arithmetic and callback allocations are
//     separate from the admitted payload.
//
// Notes: endpoint gradient caches are recycled for s/y only after search completes.
// The result's two vectors have separate backing allocations and cannot pin history.
// AI-Hints: never reuse accepted x/g as trial storage until after a successful search;
// never publish a candidate when rho/gamma admission or cancellation has failed.
func minimize(ctx context.Context, start []float64, fn Objective, plan Plan) (*Result, error) {
	// Stage 1: detach the initial coordinates and reserve independent gradient storage.
	d := len(start)
	x, g := make([]float64, d), make([]float64, d)
	if err := copyVector(ctx, x, start); err != nil {
		return nil, err
	}
	result := &Result{}
	// The initial evaluation is mandatory even when MaxEvaluations equals one.
	value, norm, err := evaluate(ctx, fn, x, g, &result.Evaluations)
	if err != nil {
		return nil, err
	}
	// Stage 2: stationarity bypasses all history, search and correction allocation.
	// In particular, a one-call plan can succeed without opening a trial budget.
	if norm > plan.GradInfTol {
		h := newHistory(d, plan.History)
		// These five vectors plus x and g fit below the admitted eight-vector bound.
		p, tx, tg := make([]float64, d), make([]float64, d), make([]float64, d)
		s, y := make([]float64, d), make([]float64, d)

		// Stage 3: test the committed gradient before admitting another iteration.
		for norm > plan.GradInfTol {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
			if result.Iterations >= plan.MaxIterations {
				return nil, ErrIterations
			}
			// Apply the bounded inverse-Hessian recurrence to the committed gradient.
			if err = h.direction(ctx, g, p); err != nil {
				return nil, err
			}
			// A strict reduction distinguishes a computed zero from an underflowed sign.
			d0, e := dot(ctx, g, p, true)
			if e != nil {
				return nil, e
			}
			if d0 >= 0 {
				return nil, ErrDescent // No unrequested steepest-descent reset.
			}
			// Use fresh per-step trial accounting; only the evaluation count is shared.
			ls := search{ctx: ctx, fn: fn, plan: plan, x: x, p: p,
				trialX: tx, trialG: tg, cacheLo: s, cacheHi: y,
				f0: value, d0: d0, evaluations: &result.Evaluations}
			accepted, e := ls.bracket(g, norm)
			if e != nil {
				return nil, e
			}
			// The search is finished; its endpoint caches can now hold actual differences.
			// Use rounded accepted coordinates, not a*p, because they may not coincide.
			for i := range x {
				if err = poll(ctx, i); err != nil {
					return nil, err
				}
				s[i], err = checkedDifference(tx[i], x[i])
				if err != nil {
					return nil, err
				}
				y[i], err = checkedDifference(tg[i], g[i])
				if err != nil {
					return nil, err
				}
			}
			// A valid search result cannot bypass correction representability checks.
			stored, e := h.insert(ctx, s, y)
			if e != nil {
				return nil, e
			}
			if !stored {
				result.SkippedPairs++ // Nonpositive rounded curvature leaves history intact.
			}
			// Commit by transferring vector ownership, not by copying the trial again.
			x, tx = tx, x
			g, tg = tg, g
			value, norm = accepted.f, accepted.norm
			result.Iterations++
			result.LastStep = accepted.a
			// The loop condition now tests this committed, already validated gradient.
		}
	}
	// Stage 4: do not publish any artifact after observed cancellation.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	// Only committed vectors escape. Scratch and ring storage remain run-local.
	result.Value = value
	result.GradientInf = norm
	result.point = x
	result.gradient = g
	return result, nil
}
