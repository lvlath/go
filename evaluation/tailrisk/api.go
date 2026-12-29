// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk admits and publishes detached empirical risk reports.
// This file delegates integer ordering and rational mass calculation.
package tailrisk

import (
	"context"
	"fmt"
)

// Compute measures empirical Value at Risk and Expected Shortfall at level.
// Exact boundary atoms contribute only the mass needed to complete the tail.
//
// Implementation:
//   - Stage 1: admit context, level and combined workspace size; reduce level.
//   - Stage 2: copy and stably merge signed integer losses into ascending order.
//   - Stage 3: calculate rank, counts and exact rational mass witnesses.
//   - Stage 4: check context and publish a detached report.
//
// Behavior highlights:
//   - All int64 losses are valid, including MinInt64 and MaxInt64. Negative values
//     represent profits; zero is an observed outcome.
//   - VaR is the exact ascending order statistic, not an interpolated quantile.
//   - T and B count subobservations of size 1/b after level reduction; ES
//     includes only the required fraction of the atom at VaR.
//   - Empty input is successful but undefined, with a reduced Level.
//
// Inputs:
//   - ctx: usable non-nil context; broken typed-nil implementations are excluded.
//   - losses: read-only cohort in common integer units, borrowed until return.
//   - level: exact confidence fraction with 0 < numerator < denominator.
//
// Returns:
//   - Result: exact witnesses and one nearest-even binary64 ES; all fields
//     are detached. Check Defined before interpreting a successful report.
//   - error: nil for defined or empty reports; otherwise Result{} is returned.
//
// Errors:
//   - ErrNilContext: nil context interface, before any other validation.
//   - ctx.Err(): existing cancellation or deadline, before level and size checks.
//   - ErrLevel: numerator is zero or not strictly less than the denominator.
//   - ErrSize: both int64 work arrays would exceed representable payload bytes.
//   - Subsequent cancellation or a defensive internal invariant failure clears
//     the entire report. Operation wrapping preserves errors.Is classification.
//
// Determinism:
//   - Ascending stable integer merge, left before right on ties; exact accumulation.
//   - Every report field is invariant under loss permutations and equivalent levels.
//
// Complexity:
//   - Time O(log b + n log n) for n >= 2, O(log b + n) for n <= 1.
//   - Space 16n useful workspace bytes plus bounded wide arithmetic and strings;
//     allocator overhead and the caller-owned source are excluded.
//
// Notes:
//   - Independent calls may run concurrently. No input retention or mutation.
//   - Cancellation polls bound logical work, not allocation latency or wall time.
//   - The final successful poll defines publication; a later cancellation does
//     not retroactively invalidate a returned result.
//   - This is descriptive empirical risk, not a forecast or risk-budget approval.
//
// AI-Hints:
//   - Never replace fractional boundary mass with strict exceedance averaging.
//   - Check MinInt64 before negating PnL in a caller-side adapter.
//   - Preserve the exact ES fraction for comparisons with integer limits;
//     the rounded value can legitimately exceed exact MaxInt64.
func Compute(ctx context.Context, losses []int64, level Level) (Result, error) {
	// Stage 1: admit in the declared precedence and reduce the confidence level.
	level, err := admit(ctx, level, len(losses))
	if err != nil {
		return Result{}, fmt.Errorf("tailrisk.Compute admission: %w", err)
	}
	// Keep the empty-success artifact distinct from the all-zero error artifact.
	result := Result{Level: level, N: len(losses)}
	if len(losses) > 0 {
		// Stage 2: sort private buffers only after the combined size is admitted.
		ordered, err := order(ctx, losses)
		if err != nil {
			return Result{}, fmt.Errorf("tailrisk.Compute order: %w", err)
		}
		// Stage 3: construct the exact witnesses from the private ordered cohort.
		result, err = mass(ctx, ordered, level)
		if err != nil {
			return Result{}, fmt.Errorf("tailrisk.Compute mass: %w", err)
		}
	}
	// Stage 4: one final gate for both empty and defined candidates.
	if err = ctx.Err(); err != nil {
		return Result{}, fmt.Errorf("tailrisk.Compute publish: %w", err)
	}
	return result, nil // Only this complete, detached candidate is published.
}

// Compute95 computes the full empirical report at 95% confidence.
// It selects the exact 5% tail for a caller that has explicitly chosen this reporting level.
//
// Implementation:
//   - Stage 1: construct the fixed reduced confidence fraction.
//   - Stage 2: delegate validation, ordering, exact arithmetic and publication to Compute.
//   - Stage 3: return its complete report and error unchanged.
//
// Behavior highlights:
//   - The level is 19/20; no floating confidence conversion or hidden sample filter.
//   - Empty cohorts preserve the selected level and remain undefined.
//
// Inputs:
//   - ctx: usable non-nil context, as required by Compute.
//   - losses: one read-only, equally weighted cohort in consistent signed integer units.
//
// Returns:
//   - Result: the same full evidence as Compute at this exact level.
//   - error: nil on success; otherwise the entirely zero Result.
//
// Errors:
//   - Same reachable error categories and precedence as Compute with a valid fixed level; ErrLevel cannot arise from this preset.
//
// Determinism:
//   - Exactly the canonical integer ordering, tie rule and exact publication of Compute.
//
// Complexity:
//   - Time O(n log n) for n >= 2, Space 16n useful workspace bytes plus bounded wide arithmetic; no extra copy.
//
// Notes:
//   - This convenience method makes no claim about a statistically adequate cohort or the suitability of the confidence level.
//
// AI-Hints:
//   - Do not interpret the 5% tail as the confidence input; for other exact levels call Compute.
func Compute95(ctx context.Context, losses []int64) (Result, error) {
	// Select the level by name, without introducing a second mathematical path.
	return Compute(ctx, losses, Level{Numerator: confidence95Numerator, Denominator: confidence95Denominator})
}

// Compute99 computes the full empirical report at 99% confidence.
// It selects the exact 1% tail for a caller that has explicitly chosen this reporting level.
//
// Implementation:
//   - Stage 1: construct the fixed reduced confidence fraction.
//   - Stage 2: delegate validation, ordering, exact arithmetic and publication to Compute.
//   - Stage 3: return its complete report and error unchanged.
//
// Behavior highlights:
//   - The level is 99/100; no floating confidence conversion or hidden sample filter.
//   - Empty cohorts preserve the selected level and remain undefined.
//
// Inputs:
//   - ctx: usable non-nil context, as required by Compute.
//   - losses: one read-only, equally weighted cohort in consistent signed integer units.
//
// Returns:
//   - Result: the same full evidence as Compute at this exact level.
//   - error: nil on success; otherwise the entirely zero Result.
//
// Errors:
//   - Same reachable error categories and precedence as Compute with a valid fixed level; ErrLevel cannot arise from this preset.
//
// Determinism:
//   - Exactly the canonical integer ordering, tie rule and exact publication of Compute.
//
// Complexity:
//   - Time O(n log n) for n >= 2, Space 16n useful workspace bytes plus bounded wide arithmetic; no extra copy.
//
// Notes:
//   - This convenience method makes no claim about a statistically adequate cohort or the suitability of the confidence level.
//
// AI-Hints:
//   - Do not interpret the 1% tail as the confidence input; for other exact levels call Compute.
func Compute99(ctx context.Context, losses []int64) (Result, error) {
	// Select the level by name, without introducing a second mathematical path.
	return Compute(ctx, losses, Level{Numerator: confidence99Numerator, Denominator: confidence99Denominator})
}

// ComputeVaR returns the exact signed integer VaR and its definition status.
// Use this projection only when the full atomic-boundary report is unnecessary.
//
// Implementation:
//   - Stage 1: delegate the complete operation to Compute with the supplied level.
//   - Stage 2: project the scalar and Defined from its report; preserve its error unchanged.
//
// Behavior highlights:
//   - A successful empty cohort returns zero with defined=false; a measured zero returns defined=true.
//   - The full canonical kernel still executes; no shortcut skips exact boundary checks.
//
// Inputs:
//   - ctx: usable non-nil context.
//   - losses: read-only signed integer losses in a common unit.
//   - level: exact rational confidence in the open unit interval.
//
// Returns:
//   - int64: the exact signed integer VaR in input units, or zero when undefined or on failure.
//   - bool: the canonical Defined flag; false on empty success or error.
//   - error: the original Compute error; check this before interpreting defined.
//
// Errors:
//   - Same sentinel categories, precedence, context errors and wrapping as Compute.
//
// Determinism:
//   - The scalar and status are identical to the corresponding canonical fields, including binary64 bits when applicable.
//
// Complexity:
//   - Time O(log b + n log n) for n >= 2; Space 16n useful workspace bytes plus bounded wide arithmetic. Projection adds O(1).
//
// Notes:
//   - A scalar projection neither reduces the sorting cost nor retains input or result aliases.
//
// AI-Hints:
//   - This projection discards ES, counts, masses and the rank; use Compute for an audit.
//   - Check error first, then defined; never infer definition from the scalar sign or zero.
func ComputeVaR(ctx context.Context, losses []int64, level Level) (int64, bool, error) {
	// Compute already guarantees the entire zero artifact on every failure.
	result, err := Compute(ctx, losses, level)
	return result.VaR, result.Defined, err // Project without changing the error or definition law.
}

// ComputeRoundedES returns the nearest-even binary64 ES and its definition status.
// Use this projection only when the full atomic-boundary report is unnecessary.
//
// Implementation:
//   - Stage 1: delegate the complete operation to Compute with the supplied level.
//   - Stage 2: project the scalar and Defined from its report; preserve its error unchanged.
//
// Behavior highlights:
//   - A successful empty cohort returns zero with defined=false; a measured zero returns defined=true.
//   - The full canonical kernel still executes; no shortcut skips exact boundary checks.
//
// Inputs:
//   - ctx: usable non-nil context.
//   - losses: read-only signed integer losses in a common unit.
//   - level: exact rational confidence in the open unit interval.
//
// Returns:
//   - float64: the nearest-even binary64 ES in input units, or zero when undefined or on failure.
//   - bool: the canonical Defined flag; false on empty success or error.
//   - error: the original Compute error; check this before interpreting defined.
//
// Errors:
//   - Same sentinel categories, precedence, context errors and wrapping as Compute.
//
// Determinism:
//   - The scalar and status are identical to the corresponding canonical fields, including binary64 bits when applicable.
//
// Complexity:
//   - Time O(log b + n log n) for n >= 2; Space 16n useful workspace bytes plus bounded wide arithmetic. Projection adds O(1).
//
// Notes:
//   - A scalar projection neither reduces the sorting cost nor retains input or result aliases.
//
// AI-Hints:
//   - This projection discards the exact fraction and all witnesses. Use Compute for exact thresholds; do not clamp rounded MaxInt64.
//   - Check error first, then defined; never infer definition from the scalar sign or zero.
func ComputeRoundedES(ctx context.Context, losses []int64, level Level) (float64, bool, error) {
	// Compute already guarantees the entire zero artifact on every failure.
	result, err := Compute(ctx, losses, level)
	return result.ES, result.Defined, err // Project without changing the error or definition law.
}
