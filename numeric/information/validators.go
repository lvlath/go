// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information validates the discrete histogram admission boundary.
// This file fixes resource, exact-count and cancellation precedence before arithmetic.
package information

import (
	"context"
	"errors"
	"fmt"
)

// checkContext polls a usable context and preserves its standard error and cause.
// On the successful path it performs only one Err call and allocates nothing.
// Implementation:
//   - Stage 1: read Err without touching context values on an active call.
//   - Stage 2: inspect Cause only after cancellation is observed.
//   - Stage 3: preserve both classes if they are not already linked.
//
// Behavior highlights: successful polling never allocates a joined error.
// Inputs: ctx is non-nil; callers must enforce the interface admission rule.
// Returns: nil while active, otherwise a cancellation error discoverable by errors.Is.
// Errors: returns the observed standard error, optionally joined with a distinct cause.
// Determinism: depends on cancellation observed at this logical poll.
// Complexity: Time O(1), Space O(1) for ordinary contexts, excluding caller implementations.
// AI-Hints: do not compare arbitrary error interface values directly; a custom
// error's dynamic type need not be comparable.
func checkContext(ctx context.Context) error {
	// The hot path does not inspect context values or allocate a wrapped error.
	err := ctx.Err()
	if err == nil {
		return nil
	}

	// Keep both the standard cancellation class and an independent caller cause.
	cause := context.Cause(ctx)
	if cause != nil && !errors.Is(err, cause) {
		return errors.Join(err, cause)
	}
	return err
}

// validate completes ordered admission without allocating an output buffer.
// Each exact total is independently bounded; empty mass is evaluated only after
// both count scans have succeeded.
// Implementation:
//   - Stage 1: admit context, common positive shape and explicit output budget.
//   - Stage 2: scan left and right independently in original index order.
//   - Stage 3: reject zero totals; return exact positive counts for the kernel.
//
// Behavior highlights: zero totals are not rejected until both exact scans succeed.
// Inputs: borrowed histograms and explicit inclusive maxBins, as in JensenShannon.
// Returns: two exact totals, or zeros and the first observed error.
// Errors: ErrNilContext, context error, ErrShape, ErrBudget, ErrExactRange,
// ErrEmptyMass; precedence is subject to cancellation at documented phase polls.
// Determinism: left scan precedes right; left empty mass precedes right empty mass.
// Complexity: Time O(k), Space O(1); no output allocation on rejected inputs.
// AI-Hints: do not combine the side scans; doing so changes observable precedence.
func validate(ctx context.Context, left, right []uint64, maxBins int) (uint64, uint64, error) {
	// Stage 1: Interface admission precedes any inspection of shape or budget.
	if ctx == nil {
		return 0, 0, ErrNilContext // Calling a method on a nil interface is invalid.
	}
	if err := checkContext(ctx); err != nil {
		return 0, 0, err
	}

	// A one-bin histogram is meaningful; a zero-length or mismatched pair is not.
	k := len(left)
	if k == 0 || k != len(right) {
		return 0, 0, ErrShape // Shape precedes all count and budget errors.
	}
	if err := checkContext(ctx); err != nil {
		return 0, 0, err // Cancellation at the budget boundary precedes budget errors.
	}

	// Divide MaxInt before checking required bytes: multiplication could overflow int.
	if maxBins <= 0 || k > maxBins || k > int(^uint(0)>>1)/floatBytes {
		return 0, 0, ErrBudget // No input element or output allocation has been touched.
	}

	// Stage 2: exactSum polls at entry (index zero) and every pollStride bins.
	leftTotal, err := exactSum(ctx, left, leftSide)
	if err != nil {
		return 0, 0, err // Keep the first left failure even if right is also invalid.
	}
	rightTotal, err := exactSum(ctx, right, rightSide)
	if err != nil {
		return 0, 0, err // A right range error precedes any left empty-mass error.
	}

	// Stage 3: separate the zero-mass phase from both complete range scans.
	if err := checkContext(ctx); err != nil {
		return 0, 0, err
	}
	if leftTotal == 0 {
		return 0, 0, fmt.Errorf("%s: %w", leftSide, ErrEmptyMass)
	}
	if rightTotal == 0 {
		return 0, 0, fmt.Errorf("%s: %w", rightSide, ErrEmptyMass)
	}
	return leftTotal, rightTotal, nil // Both divisors are now strictly positive.
}

// exactSum accumulates one histogram without overflow or integer precision loss.
// Before each addition, the running sum is already in [0, MaxTotal].
// Implementation: poll at index zero and every pollStride bins, then check the
// remaining admissible mass before adding the next count.
// Inputs: a usable context, borrowed counts, and a fixed side label.
// Returns: exact total (possibly zero), or zero and an error.
// Errors: context error; ErrExactRange wrapped with the first offending side/index.
// Determinism: ascending original index, with no parallel or reordered summation.
// Complexity: Time O(k), Space O(1).
// AI-Hints: even MaxUint64 is safe to reject; never add before the subtraction guard.
func exactSum(ctx context.Context, counts []uint64, side string) (uint64, error) {
	var sum uint64 // The exact additive identity is inside the admitted range.
	for i, count := range counts {
		// Index zero is also the phase-entry cancellation poll.
		if i%pollStride == 0 {
			if err := checkContext(ctx); err != nil {
				return 0, err
			}
		}
		// The invariant sum <= MaxTotal makes the subtraction safe, even for huge counts.
		if count > MaxTotal-sum {
			return 0, fmt.Errorf("%s[%d]: %w", side, i, ErrExactRange)
		}
		sum += count // This addition is proven <= MaxTotal before evaluation.
	}
	return sum, nil // Zero is legal here; the caller owns the later mass check.
}
