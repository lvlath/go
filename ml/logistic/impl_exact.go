// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements exceptional-range arithmetic for the shared objective.
// This file replays only affected scalars over original binary64 operands using exact rational arithmetic.
package logistic

import (
	"context"
	"math/big"
)

// rat converts an admitted finite binary64 value into its exact rational representation.
// No decimal parsing or additional float rounding is involved. Complexity: bounded wide conversion.
func rat(x float64) *big.Rat {
	return new(big.Rat).SetFloat64(x)
}

// productRat forms an exact product of two admitted finite operands.
// Both operands are converted before multiplication, preserving subnormal products.
// Complexity: variable-precision rational arithmetic with bounded binary64 operands.
func productRat(x, y float64) *big.Rat {
	return new(big.Rat).Mul(rat(x), rat(y))
}

// rounded publishes a rational scalar with one nearest binary64 rounding.
// A rounded zero is valid; an infinite required output is ErrNumeric.
// Complexity: variable-precision conversion; the caller owns the rational scratch.
func rounded(r *big.Rat) (float64, error) {
	v, _ := r.Float64()
	if !finite(v) {
		return 0, ErrNumeric
	}
	return v, nil
}

// exactLogit replays the complete affine expression instead of its failed partial sum.
// Intermediate products may exceed binary64 range and still cancel to a representable logit.
// Errors: ctx.Err() during replay, ErrNumeric for an unrepresentable final logit.
// Complexity: O(d) wide operations and constant-count rational scratch values.
func exactLogit(ctx context.Context, w, x []float64) (float64, error) {
	// Reuse rational receivers across the dot product, rather than allocating per feature.
	var sum, weight, feature, term big.Rat
	sum.SetFloat64(w[0])
	for j, v := range x {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		weight.SetFloat64(w[j+1])
		feature.SetFloat64(v)
		term.Mul(&weight, &feature)
		sum.Add(&sum, &term)
	}
	return rounded(&sum)
}

// exactPriorGradient preserves the scaled centered derivative across tiny intermediates.
// Use the same rounded transcendental terms as the ordinary path, but postpone scaling and division rounding.
// Complexity: constant-count wide operations; zero mass returns an exact zero.
func exactPriorGradient(b, mass float64) *big.Rat {
	numerator, denominator := priorTerms(b)
	v := productRat(mass/2, numerator)
	return v.Quo(v, rat(denominator))
}

// wideGradient identifies a coefficient whose complete derivative needs a rational reduction.
// Only flagged coordinates allocate a wide sum, never a dense d-by-d structure.
type wideGradient struct {
	index int
	sum   big.Rat
}

// replay evaluates all affected scalars in one ordered scan of the admitted sample.
// The ordinary-path outputs for unaffected coordinates are retained unchanged.
// Implementation:
//   - Collect flagged coordinates in ascending order.
//   - Recompute each row logit once; accumulate the rounded math terms exactly.
//   - Apply normalization and regularization before rounding each affected scalar once.
//
// Behavior highlights: wide intermediates are permitted even when individual float products overflow.
// Inputs: w is the trial point; g and f contain ordinary results; count matches the sticky flags.
// Returns: a finite complete objective and repaired gradient, or an error.
// Errors: ctx.Err() or ErrNumeric; incomplete output remains private to Fit.
// Determinism: rows and flagged coefficient indices retain original ascending order.
// Complexity: O(n*d) logit work plus O(n*k+d) wide operations, k<=d+1; O(k) wide sums.
// Notes: each rational operand has a finite binary64 exponent; sums add at most log2(n) bits,
// and division by n adds at most log2(n) denominator bits. Actual limb work is not constant time.
// AI-Hints: do not use rounded failed sums or allocate a Hessian for exceptional arithmetic.
func (ev *evaluator) replay(ctx context.Context, w, g []float64, f float64, needObjective bool, count int) (float64, error) {
	// Allocate only the coordinates with a failed ordinary reduction.
	wide := make([]wideGradient, 0, count)
	for j, a := range ev.grad {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		if a.bad {
			wide = append(wide, wideGradient{index: j})
		}
	}
	var total big.Rat
	if err := ev.replayRows(ctx, w, wide, &total, needObjective); err != nil {
		return 0, err
	}
	if needObjective {
		var err error
		f, err = ev.exactObjective(ctx, w, &total)
		if err != nil {
			return 0, err
		}
	}
	// Round each completed derivative independently in original coordinate order.
	// The rational sums contain original factors, not partially rounded float reductions.
	for i := range wide {
		if err := poll(ctx, i); err != nil {
			return 0, err
		}
		j := wide[i].index
		v, err := ev.exactGradient(w, &wide[i])
		if err != nil {
			return 0, err
		}
		g[j] = v
	}
	return f, nil
}

// replayRows accumulates exactly the requested loss and derivative expressions.
// A common logit and residual per row avoids repeating the dot product per coordinate.
// Implementation: replay the shared predictor and accumulate exact products of its rounded math terms.
// Inputs: admitted data in ev; finite w; zeroed selected sums and total.
// Returns: accumulated rational sums, or the original context/numeric error.
// Determinism: row-major order, ascending selected coordinates.
// Complexity: O(n*d) ordinary logit operations plus O(n*k) wide terms; cancellation is polled in both loops.
// Notes: this does not replace math.Exp or math.Log1p with arbitrary-precision transcendental evaluation.
func (ev *evaluator) replayRows(ctx context.Context, w []float64, wide []wideGradient, total *big.Rat, needObjective bool) error {
	// Reuse wide receivers and convert the shared residual at most once per row.
	var rowLoss, rowResidual, feature, term big.Rat
	for i, y := range ev.data.Y {
		row := ev.data.X[i*ev.data.Cols : (i+1)*ev.data.Cols]
		z, err := logit(ctx, w, row)
		if err != nil {
			return err
		}
		// Transcendental results remain binary64; only their subsequent reduction is exact.
		if needObjective {
			rowLoss.SetFloat64(loss(z, y))
			total.Add(total, &rowLoss)
		}
		if len(wide) == 0 {
			continue // Objective-only replay has no derivative work.
		}
		rowResidual.SetFloat64(residual(z, y))
		for k := range wide {
			if err := poll(ctx, k); err != nil {
				return err
			}
			j := wide[k].index
			// The intercept coordinate uses the implicit feature one, while slopes
			// use the original row factor. Do not replay from a rounded product.
			if j == 0 {
				wide[k].sum.Add(&wide[k].sum, &rowResidual)
			} else {
				feature.SetFloat64(row[j-1])
				term.Mul(&rowResidual, &feature)
				wide[k].sum.Add(&wide[k].sum, &term)
			}
		}
	}
	return nil
}

// exactObjective adds the prior and regularization to the replayed row-loss sum.
// All scaling and additions are exact until one final binary64 conversion.
// Complexity: O(d) wide operations; no intercept penalty and no n+a denominator.
func (ev *evaluator) exactObjective(ctx context.Context, w []float64, sum *big.Rat) (float64, error) {
	sum.Add(sum, productRat(ev.plan.BalancedPriorMass, priorLoss(w[0])))
	sum.Quo(sum, rat(float64(ev.data.Rows)))
	for j, v := range w[1:] {
		if err := poll(ctx, j); err != nil {
			return 0, err
		}
		q := productRat(v, v)
		q.Mul(q, rat(ev.plan.L2/2))
		sum.Add(sum, q)
	}
	return rounded(sum)
}

// exactGradient finalizes one replayed derivative using its own coordinate policy.
// The intercept receives only the prior derivative; slopes receive only L2.
// Complexity: constant-count wide operations per coordinate.
func (ev *evaluator) exactGradient(w []float64, coordinate *wideGradient) (float64, error) {
	j, sum := coordinate.index, &coordinate.sum
	if j == 0 {
		sum.Add(sum, exactPriorGradient(w[0], ev.plan.BalancedPriorMass))
	}
	sum.Quo(sum, rat(float64(ev.data.Rows)))
	if j > 0 {
		sum.Add(sum, productRat(ev.plan.L2, w[j]))
	}
	return rounded(sum)
}
