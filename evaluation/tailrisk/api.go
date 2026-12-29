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
//   - All int64 losses are valid. Negative values represent profits.
//   - Empty input is successful but undefined, with a reduced Level.
//
// Inputs:
//   - ctx: usable non-nil context; broken typed-nil implementations are excluded.
//   - losses: read-only cohort in common integer units, borrowed until return.
//   - level: exact confidence fraction with 0 < numerator < denominator.
//
// Returns:
//   - Result: exact witnesses and one rounded ES; zero Result on every error.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrLevel, ErrSize in admission order.
//   - Subsequent cancellation or a defensive internal invariant failure.
//
// Determinism:
//   - Ascending stable integer merge, left before right on ties; exact accumulation.
//
// Complexity:
//   - Time O(n log n), Space 16n payload bytes plus bounded wide arithmetic.
//
// Notes:
//   - Independent calls may run concurrently. No input retention or mutation.
//   - Cancellation polls bound logical work, not allocation latency or wall time.
//
// AI-Hints:
//   - Never replace fractional boundary mass with strict exceedance averaging.
//   - Check MinInt64 before negating PnL in a caller-side adapter.
func Compute(ctx context.Context, losses []int64, level Level) (Result, error) {
	level, err := admit(ctx, level, len(losses))
	if err != nil {
		return Result{}, fmt.Errorf("tailrisk.Compute admission: %w", err)
	}
	result := Result{Level: level, N: len(losses)}
	if len(losses) > 0 {
		ordered, err := order(ctx, losses)
		if err != nil {
			return Result{}, fmt.Errorf("tailrisk.Compute order: %w", err)
		}
		result, err = mass(ctx, ordered, level)
		if err != nil {
			return Result{}, fmt.Errorf("tailrisk.Compute mass: %w", err)
		}
	}
	if err = ctx.Err(); err != nil {
		return Result{}, fmt.Errorf("tailrisk.Compute publish: %w", err)
	}
	return result, nil
}
