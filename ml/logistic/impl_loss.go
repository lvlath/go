// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements the shared linear predictor and regularized mean loss.
// This file owns the compensated ordinary path and the orchestration of exact replay.
package logistic

import (
	"context"
	"math"
)

// accumulator reduces binary64 terms in arrival order using Neumaier compensation.
// Once a dangerous operation is observed, only a replay from the operands may publish the scalar.
type accumulator struct {
	s, c float64 // Rounded running sum and accumulated correction.
	bad  bool    // Sticky request for exact replay; partial sums are then discarded.
}

// add incorporates one term without losing a smaller addend solely to the running sum.
// The caller must replay the entire scalar on a nonfinite sum or compensation.
// Implementation:
//   - Stop accumulating a scalar already marked for replay; keep scanning other coordinates.
//   - Recover the rounding residual using the larger absolute operand first.
//   - Record any nonfinite intermediate; never treat it as a valid reduction.
//
// Complexity: O(1) time and space, without allocation.
func (a *accumulator) add(x float64) {
	// A previously failed scalar cannot be recovered from rounded partial sums.
	if a.bad {
		return
	}
	// Force a binary64 boundary before computing the rounding correction.
	t := float64(a.s + x)
	// Neumaier selects the larger magnitude first; Kahan alone does not cover
	// the case where a newly arriving term exceeds the accumulated magnitude.
	if math.Abs(a.s) >= math.Abs(x) {
		a.c = float64(a.c + float64(float64(a.s-t)+x))
	} else {
		a.c = float64(a.c + float64(float64(x-t)+a.s))
	}
	// Preserve the scan order and flag overflow or invalid compensation.
	a.s = t
	a.bad = !finite(t) || !finite(a.c)
}

// productHazard identifies a product that cannot safely feed a compensated reduction.
// A zero product of two nonzero operands also requires replay before subsequent scaling.
// Complexity: O(1) time and space; a representable subnormal is not itself an error.
func productHazard(x, y, v float64) bool {
	return !finite(v) || (v == 0 && x != 0 && y != 0)
}

// product adds one rounded product while detecting overflow and underflow to zero.
// Exact replay uses the original factors, never the failed product.
// Complexity: O(1) time and space.
func (a *accumulator) product(x, y float64) {
	// Separate multiplication and addition to keep the rounding policy explicit.
	v := float64(x * y)
	a.bad = a.bad || productHazard(x, y, v)
	a.add(v)
}

// value returns the corrected sum and whether it is safe to publish.
// A finite corrected sum is insufficient if an earlier operation lost range.
// Complexity: O(1) time and space.
func (a accumulator) value() (float64, bool) {
	v := float64(a.s + a.c)
	return v, !a.bad && finite(v)
}

// mean initializes a new accumulator with the corrected sum divided by real rows.
// It propagates replay requirements across the normalization boundary.
// Complexity: O(1) time and space.
func (a accumulator) mean(n float64) accumulator {
	v, ok := a.value()
	q := float64(v / n)
	// If normalization rounds a nonzero sum to zero, later terms must use the exact expression.
	return accumulator{s: q, bad: !ok || (v != 0 && q == 0)}
}

// logit computes b+x^T*w for both Fit and Predict without clipping.
// A hazardous product or reduction restarts the scalar with exact binary64 operands.
// Implementation:
//   - Seed the compensated sum with the intercept.
//   - Scan features in their original order with bounded cancellation polling.
//   - Publish the corrected sum or replay the complete dot product.
//
// Inputs: validated finite weights and row, with len(w)=len(x)+1.
// Returns: finite logit, or zero and ctx.Err()/ErrNumeric on failure.
// Complexity: O(d) ordinary time, O(1) ordinary scratch; exact replay adds wide arithmetic.
// AI-Hints: do not use a separately rounded sigmoid to recover the logit.
func logit(ctx context.Context, w, x []float64) (float64, error) {
	// Include b first so the order is identical for training and inference.
	a := accumulator{s: w[0]}
	for j, v := range x {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		a.product(w[j+1], v)
	}
	// Exact replay is exceptional, including cancellation of overflowing products.
	if v, ok := a.value(); ok {
		return v, nil
	}
	return exactLogit(ctx, w, x)
}

// sigmoid maps a finite logit to a probability without a positive exponential argument.
// Endpoints zero and one are valid rounded probabilities, not clipped logits.
// Complexity: O(1) time and space.
func sigmoid(z float64) float64 {
	// This branch negates a nonnegative logit, so the exponential cannot overflow.
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	// Reuse exp(z), which is bounded by one on this branch.
	e := math.Exp(z)
	return e / (1 + e)
}

// loss computes binary cross-entropy directly in logit space.
// Using softplus of the signed error margin avoids subtracting nearly equal large numbers.
// Inputs: finite z and admitted binary y; returns nonnegative loss in nats.
// Complexity: O(1) time and space.
func loss(z float64, y uint8) float64 {
	// Reverse the margin for a positive target before evaluating softplus.
	if y == 1 {
		z = -z
	}
	return math.Max(0, z) + math.Log1p(math.Exp(-math.Abs(z)))
}

// residual computes the derivative of binary loss with respect to its logit.
// The positive-label branch preserves the small negative derivative even when sigmoid(z) rounds to one.
// Complexity: O(1) time and space.
// AI-Hints: never replace -sigmoid(-z) by sigmoid(z)-1; z=40 is a counterexample.
func residual(z float64, y uint8) float64 {
	// Evaluate the complementary sigmoid directly, preserving its representable tail.
	if y == 1 {
		return -sigmoid(-z)
	}
	return sigmoid(z)
}

// priorLoss evaluates a zero-feature pseudo-observation with mean label one half.
// The pseudo-row contributes no slope derivative and is not an additional denominator row.
// Complexity: O(1) time and space.
func priorLoss(b float64) float64 {
	abs := math.Abs(b)
	return abs/2 + math.Log1p(math.Exp(-abs))
}

// priorTerms expresses the centered sigmoid derivative as a signed ratio.
// Expm1 preserves tiny intercepts without halving b or subtracting rounded probabilities.
// Returns: signed numerator 1-exp(-abs(b)) and denominator 1+exp(-abs(b)).
// Complexity: O(1) time and space; both exponential arguments are nonpositive.
func priorTerms(b float64) (float64, float64) {
	abs := math.Abs(b)
	return math.Copysign(-math.Expm1(-abs), b), 1 + math.Exp(-abs)
}

// addPriorGradient adds a*(sigmoid(b)-1/2) without prematurely rounding the centered sigmoid.
// A nonzero product or quotient that rounds to zero requires replay of the complete derivative.
// Complexity: O(1) ordinary time and space.
func (a *accumulator) addPriorGradient(b, mass float64) {
	// The allowed positive mass is far above the subnormal range, so halving it is exact.
	numerator, denominator := priorTerms(b)
	scaled := float64((mass / 2) * numerator)
	v := float64(scaled / denominator)
	a.bad = a.bad || productHazard(mass/2, numerator, scaled) || (scaled != 0 && v == 0)
	a.add(v)
}

// evaluator owns reusable scratch for one serial optimization and its independent verification.
// Data and Plan are borrowed only within Fit; no evaluator storage reaches Model.
type evaluator struct {
	data Data
	plan Plan
	grad []accumulator // One compensated reduction per coefficient, including the intercept.
}

// evaluate computes the same objective and complete gradient at every borrowed point.
// It resets all scratch before each callback so rejected trials cannot influence later evaluations.
// Implementation:
//   - Check the evaluation boundary, reset reductions and scan rows once.
//   - Attach the prior, normalize by n and add slope-only regularization.
//   - Replay all hazardous scalars together, then check cancellation before returning.
//
// Behavior highlights: no transformed features, hidden observations or retained trial state.
// Inputs: ctx is active; w and g are solver-owned, equally sized coefficient vectors.
// Returns: finite mean objective with all g coordinates populated, or an error.
// Errors: ctx.Err() or ErrNumeric; the solver discards an incomplete gradient on error.
// Determinism: row-major scan and ascending coefficient finalization, including replay.
// Complexity: O(n*d) ordinary time, O(d) scratch reused across calls. Wide arithmetic is additional.
// Notes: the evaluator is local to one Fit, and callbacks must run serially.
// AI-Hints: changing the denominator to n+a changes the regularization strength.
func (ev *evaluator) evaluate(ctx context.Context, w, g []float64) (float64, error) {
	// Reset prior evaluation state and reject a nonfinite solver coordinate defensively.
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// The solver guarantees equal dimensions; reject a broken callback contract before indexing.
	if len(w) != len(ev.grad) || len(g) != len(w) {
		return 0, ErrNumeric
	}
	for j, v := range w {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		if !finite(v) {
			return 0, ErrNumeric
		}
		ev.grad[j] = accumulator{}
	}
	// Scan the original sample; no augmented matrix or per-row storage is needed.
	total, err := ev.scan(ctx, w)
	if err != nil {
		return 0, err
	}
	// The prior is an intercept-only term in the numerator.
	total.product(ev.plan.BalancedPriorMass, priorLoss(w[0]))
	ev.grad[0].addPriorGradient(w[0], ev.plan.BalancedPriorMass)
	// Finalize both reductions, with a single replay if any scalar needs wider range.
	return ev.finalize(ctx, w, g, total)
}

// scan accumulates real-row losses and all analytic derivatives in one pass.
// Logits are never stored, sorted, normalized, or reconstructed from probabilities.
// Implementation: compute each logit once, then accumulate loss, residual and feature-weighted residuals.
// Inputs: admitted row-major sample, finite w and reset workspace.
// Returns: the real-row loss sum and gradient reductions in ev.grad; flags may request exact replay.
// Errors: ctx.Err() or ErrNumeric from the shared linear predictor.
// Determinism: rows and columns are traversed in input order.
// Notes: prior and L2 are deliberately absent from this stage.
// AI-Hints: never compute the derivative from a rounded published probability.
// Complexity: O(n*d) ordinary time and O(1) scratch beyond ev.grad.
func (ev *evaluator) scan(ctx context.Context, w []float64) (accumulator, error) {
	var total accumulator
	for i, y := range ev.data.Y {
		row := ev.data.X[i*ev.data.Cols : (i+1)*ev.data.Cols]
		// The predictor polls cancellation even for a one-column row.
		z, err := logit(ctx, w, row)
		if err != nil {
			return accumulator{}, err
		}
		total.add(loss(z, y))
		r := residual(z, y)
		// The intercept feature is implicitly one.
		ev.grad[0].add(r)
		for j, x := range row {
			if err := poll(ctx, j); err != nil {
				return accumulator{}, err
			}
			ev.grad[j+1].product(r, x)
		}
	}
	return total, nil
}

// objective reduces the regularized mean loss without penalizing the intercept.
// A failed intermediate square or scaled square requests replay of the whole objective.
// Implementation: divide the compensated numerator by real rows, then add slope-only penalties.
// Inputs: total includes the balanced prior; w is the intercept-first trial point.
// Returns: an ordinary reduction or a sticky replay request, not a prematurely rounded final loss.
// Determinism: regularize slopes in ascending coordinate order.
// Complexity: O(d) time, O(1) scratch; ctx.Err() is propagated before publication.
// AI-Hints: never regularize w[0] or normalize the L2 penalty by the row count.
func (ev *evaluator) objective(ctx context.Context, w []float64, total accumulator) (accumulator, error) {
	// Only real observations determine the normalization.
	obj := total.mean(float64(ev.data.Rows))
	for j, v := range w[1:] {
		if err := poll(ctx, j); err != nil {
			return accumulator{}, err
		}
		q := float64(v * v)
		obj.bad = obj.bad || productHazard(v, v, q)
		obj.product(ev.plan.L2/2, q)
	}
	return obj, nil
}

// finalize produces the mean-loss gradient and identifies the scalars needing exact replay.
// The ordinary path allocates no additional workspace; wide replay revisits each row only once.
// Implementation: finalize the objective, normalize gradient coordinates, apply L2 to slopes,
// and replay exactly the scalars whose ordinary reductions failed before the final context check.
// Inputs: trial point w, writable g, prior-inclusive total and populated ev.grad.
// Returns: one finite objective and the complete gradient, or an error.
// Errors: cancellation or an unrepresentable required scalar; no partial result is published.
// Determinism: ascending coefficient order, then one row-major replay.
// AI-Hints: never replace a failed coordinate by its partial floating-point sum.
// Complexity: O(d) ordinary time, O(1) ordinary scratch; replay costs O(n*d) wide operations at most.
func (ev *evaluator) finalize(ctx context.Context, w, g []float64, total accumulator) (float64, error) {
	obj, err := ev.objective(ctx, w, total)
	if err != nil {
		return 0, err
	}
	f, objectiveOK := obj.value()
	// Reuse the sticky flags to identify gradients needing a full replay.
	badCount := 0
	for j := range g {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		q := ev.grad[j].mean(float64(ev.data.Rows))
		if j > 0 {
			q.product(ev.plan.L2, w[j])
		}
		v, ok := q.value()
		if !ok {
			badCount++
		}
		ev.grad[j].bad = !ok
		g[j] = v
	}
	// A single exceptional pass handles all flagged coordinates and the loss, if required.
	if !objectiveOK || badCount != 0 {
		f, err = ev.replay(ctx, w, g, f, !objectiveOK, badCount)
		if err != nil {
			return 0, err
		}
	}
	return f, ctx.Err()
}
