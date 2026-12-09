// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino validates context, scaling policy and paired observations.
// This file owns admission precedence and never modifies the input slices.
package sortino

import (
	"context"
	"errors"
	"fmt"
	"math"
)

// cancellationStride bounds the number of observations between scan polls.
// Admission and the final publication gate also poll, including for empty data.
const cancellationStride = 1024

// validate rejects context, option and shape failures before the scan.
// Missing nonempty counterparts are shape failures with a second identity.
//
// Implementation:
//   - Stage 1: reject an absent or already completed context.
//   - Stage 2: admit only finite nonnegative K, including signed zero.
//   - Stage 3: require equal lengths and preserve both applicable shape identities.
//
// Behavior highlights:
//   - Does not inspect any observation or allocate an excess vector.
//   - Nil and allocated empty slices are equivalent when both lengths are zero.
//
// Inputs:
//   - ctx: caller context; returns and target: read-only slice headers; opts: value policy.
//
// Returns:
//   - nil for structurally admitted data; the scan still must validate each pair.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrInvalidOption, ErrShape and optionally ErrNilInput.
//
// Determinism:
//   - Context, options and shape checks occur in precisely that order.
//
// Complexity:
//   - Time O(1), Space O(1); an error join may allocate a fixed-size diagnostic.
//
// AI-Hints:
//   - Do not reject nil slices unconditionally; do not check finiteness before shape.
func validate(ctx context.Context, returns, target []float64, opts Options) error {
	// Stage 1: avoid dereferencing a missing interface or admitting canceled work.
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// Stage 2: reject invalid scaling before touching even an empty batch.
	if !finite(opts.PeriodsPerYear) || opts.PeriodsPerYear < 0 {
		return ErrInvalidOption
	}
	// Stage 3: equal lengths permit safe paired indexing; retain missing-input identity.
	if len(returns) != len(target) {
		if returns == nil || target == nil {
			return errors.Join(ErrShape, ErrNilInput) // Both caller-relevant categories apply.
		}
		return ErrShape
	}
	return nil
}

// finite reports whether x is a valid finite binary64 operand.
// It admits normals, subnormals and both signed zeros without a magnitude tolerance.
//
// Implementation:
//   - Reject NaN first and either infinity next; no arithmetic conversion is needed.
//
// Complexity:
//   - Time O(1), Space O(1); pure classification, independent of any other input.
//
// AI-Hints:
//   - Do not reject subnormal values or treat NaN as zero.
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// validatePair reports the first offending field at the current index.
// It guards exact bit decoding from nonfinite encodings before accumulation.
//
// Implementation:
//   - Stage 1: classify the return; wrap ErrNonFinite with its index on failure.
//   - Stage 2: classify the matched target with the same rule.
//   - Stage 3: admit the pair only if both fields are finite.
//
// Inputs:
//   - index: zero-based input position; value and target: matched per-period fractions.
//
// Returns:
//   - nil for a finite pair, otherwise an indexed error preserving ErrNonFinite.
//
// Determinism:
//   - Return before target within one pair; the caller scans indices ascending.
//
// Complexity:
//   - Time O(1), Space O(1) on a fixed machine; formatting only on failure.
//
// AI-Hints:
//   - Equal infinities must not take the exact-zero fast path in the accumulator.
func validatePair(index int, value, target float64) error {
	// Admit the return before the target to keep diagnostic ordering stable.
	if !finite(value) {
		return fmt.Errorf("returns[%d]: %w", index, ErrNonFinite)
	}
	// Do not subtract or compare the pair until the target is finite as well.
	if !finite(target) {
		return fmt.Errorf("targetPerPeriod[%d]: %w", index, ErrNonFinite)
	}
	return nil
}
