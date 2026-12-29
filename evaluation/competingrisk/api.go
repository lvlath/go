// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk estimates cumulative incidence for competing absorbing events.
// This file owns admission, cancellation and projections of the canonical curve.
package competingrisk

import "context"

// Estimate computes the nonparametric Aalen-Johansen curve for two causes.
// All subjects start at zero; a censor represents the last confirmed event-free tick.
//
// Implementation:
//   - Stage 1: Admit context, row budget, payload representability and all original rows.
//   - Stage 2: Copy and sort the histories, count unique durations and evaluate one grouped kernel.
//   - Stage 3: Check cancellation before publishing a detached, complete curve.
//
// Behavior highlights:
//   - Both causes share the pre-event survival and risk set, including same-tick censors.
//   - Censor-only groups are retained; no residual probability is reassigned or normalized.
//
// Inputs:
//   - ctx: usable non-nil context; typed-nil implementations with unusable methods are unsupported.
//   - rows: read-only histories, one per subject, common normalized discrete time unit.
//   - maxRows: explicit positive limit, at most 10,000,000; not a physical-memory guarantee.
//
// Returns:
//   - *CurveResult: caller-owned curve with one point per unique duration; nil on any error.
//   - error: nil on success; sentinel identity or context error preserved on failure.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrBudget, ErrEmpty, in that order before row validation.
//   - ErrTime before ErrCause within each row; the first malformed original row wins.
//   - ErrNumeric for an invalid internal risk, product, accumulation or probability balance.
//   - ctx.Err() at later checkpoints; no partial result is published.
//
// Determinism: ascending unique durations; tied rows contribute integer counts, not cause priority.
// Complexity: Time O(n log n), Space O(n+m) including the copy and m output points.
// Notes: standard sorting is not interruptible; concurrent input mutation is unsupported.
// Independent calls and read-only queries on unchanged results are safe. A cancellation after
// the final successful poll does not retroactively revoke the returned result.
// AI-Hints:
//   - Do not treat a competing event as censoring or extrapolate beyond observed support.
//   - Do not choose a cohort using observed winners, or confuse censoring with financial closure.
func Estimate(ctx context.Context, rows []Subject, maxRows int) (*CurveResult, error) {
	// Stage 1: reject a nil interface before calling any context method.
	if ctx == nil {
		return nil, ErrNilContext
	}
	// Existing cancellation has priority over even an invalid budget.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Admit worst-case copy and result payload before allocating either buffer.
	if err := validateBudget(len(rows), maxRows); err != nil {
		return nil, err
	}
	// An empty but budget-admitted cohort cannot define a risk denominator.
	if len(rows) == 0 {
		return nil, ErrEmpty
	}
	// Validate original coordinates and causes before sorting changes their order.
	if err := validateRows(ctx, rows); err != nil {
		return nil, err
	}
	// Stage 2: prepare a private ordered copy and an exact output capacity.
	ordered, m, err := prepare(ctx, rows)
	if err != nil {
		return nil, err
	}
	// Evaluate the only numerical kernel; never expose its partial workspace.
	points, err := buildCurve(ctx, ordered, m)
	if err != nil {
		return nil, err
	}
	// Stage 3: publish only after the final cancellation checkpoint.
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return &CurveResult{Initial: len(rows), Points: points}, nil
}

// EstimateAt estimates a cohort and projects the curve at a requested duration.
// It is a convenience for one query, not an alternative or truncated estimator.
// Implementation: call Estimate once; on success delegate to CurveResult.At.
// Behavior highlights: an unsupported time is a successful unavailable query, not a zero risk.
// Inputs: ctx, rows and maxRows follow Estimate; t is a normalized discrete duration.
// Returns: the projected Point, its availability flag and the Estimate error; on error,
// Point{}, false, err. On unsupported t, Point{}, false, nil.
// Errors: exactly the Estimate errors; an invalid query does not bypass cohort admission.
// Determinism: identical to Estimate followed by At, including returned witness time.
// Complexity: Time O(n log n + log m), Space O(n+m), including the discarded curve.
// Notes: for repeated queries, retain one Estimate result instead of calling this wrapper repeatedly.
// AI-Hints: check both error and availability; do not use a false flag as an observed zero.
func EstimateAt(ctx context.Context, rows []Subject, maxRows int, t int64) (Point, bool, error) {
	// Preserve all admission and cancellation semantics, including malformed suffixes.
	curve, err := Estimate(ctx, rows, maxRows)
	if err != nil {
		return Point{}, false, err
	}
	// Query only the complete detached curve, without introducing extrapolation.
	point, ok := curve.At(t)
	return point, ok, nil
}

// EstimateFinal estimates a cohort and returns its last observed point.
// This projection is useful for terminal support diagnostics, not a fixed-horizon query.
// Implementation: call Estimate once and read its guaranteed nonempty final point.
// Behavior highlights: residual survival may remain positive at the last observed duration.
// Inputs: ctx, rows and maxRows have exactly the Estimate admission and ownership rules.
// Returns: the last Point, or Point{} and the original error on failure.
// Errors: the Estimate error set, unchanged.
// Determinism: identical to the final point of Estimate, including original group counts.
// Complexity: Time O(n log n), Space O(n+m), including the discarded curve.
// Notes: different cohorts can have different terminal times; use EstimateAt for a common horizon.
// AI-Hints: the last observed time is not necessarily the precommitted research horizon.
func EstimateFinal(ctx context.Context, rows []Subject, maxRows int) (Point, error) {
	// Keep one canonical admission and numerical implementation.
	curve, err := Estimate(ctx, rows, maxRows)
	if err != nil {
		return Point{}, err
	}
	// A successful Estimate always has at least one point.
	return curve.Points[len(curve.Points)-1], nil
}
