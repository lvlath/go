// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss implements ordered exact evaluation of admitted row sources.
// This file separates optional trace publication from shared accumulation.
package pairedloss

import (
	"context"
	"fmt"
	"math"
)

// score admits and allocates both trace buffers, then scans into private state.
// O(n*W) time and O(n+W) space; any failure discards the entire candidate.
func score(ctx context.Context, n int, rowAt func(int) Row) (Result, error) {
	// Prove native-int aggregate payload representability before either allocation.
	if n > math.MaxInt/traceBytesPerRow {
		return Result{}, fmt.Errorf("Score trace payload: %w", ErrRange)
	}
	// make retains the non-nil empty-success distinction even when n is zero.
	out := Result{RowDelta: make([]float64, n), Paired: make([]bool, n)}
	var a Accumulator
	if err := scan(ctx, opScore, n, rowAt, &a, &out); err != nil {
		return Result{}, err
	}
	// Do not expose a trace until all summary metrics and the final context poll succeed.
	summary, err := finish(ctx, &a)
	if err != nil {
		return Result{}, err
	}
	out.Summary = summary
	return out, nil
}

// summarize evaluates without allocating trace memory or admitting row-delta range.
// O(n*W) time and O(W) space; final publication shares score's finish boundary.
func summarize(ctx context.Context, n int, rowAt func(int) Row) (Summary, error) {
	var a Accumulator
	if err := scan(ctx, opSummarize, n, rowAt, &a, nil); err != nil {
		return Summary{}, err
	}
	return finish(ctx, &a)
}

// scan accumulates rows in ascending order into an exclusively owned candidate.
// A non-nil trace requests row rounding; nil means no row publication, not error suppression.
// The caller owns rollback and final context admission. O(n*W) time, O(W) scratch.
func scan(ctx context.Context, op string, n int, rowAt func(int) Row, a *Accumulator, trace *Result) error {
	for i := 0; i < n; i++ {
		// Poll before the first row and each subsequent block, including all-masked blocks.
		if i%contextStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		r := rowAt(i)
		// Validate each available component before capacity or arithmetic checks for this row.
		if err := a.admitRow(r); err != nil {
			return fmt.Errorf("%s row %d: %w", op, i, err)
		}
		model, base, paired := a.accept(r)
		// Unpaired trace slots retain their initialized +0/false values. A summary-only
		// scan never rounds a row delta, even if that delta would overflow binary64.
		if trace == nil || !paired {
			continue
		}
		delta, negative := difference(&base, &model)
		v, ok := delta.round(1, negative)
		if !ok {
			return fmt.Errorf("%s RowDelta[%d]: %w", op, i, ErrRange)
		}
		trace.RowDelta[i], trace.Paired[i] = v, true
	}
	return nil
}

// finish admits cancellation at the summary boundary, rounds the exact state,
// and polls again before returning success. O(W) time and scratch.
func finish(ctx context.Context, a *Accumulator) (Summary, error) {
	if err := ctx.Err(); err != nil {
		return Summary{}, err
	}
	summary, err := a.Summary()
	if err != nil {
		return Summary{}, err
	}
	if err := ctx.Err(); err != nil {
		return Summary{}, err
	}
	return summary, nil
}
