// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands validates caller policy and history before numerical processing.
// This file owns error precedence, cancellation polling and checked result allocation.
package bbands

import (
	"context"
	"fmt"
	"math"
)

const (
	// pollStride bounds the number of observations between cancellation checks.
	pollStride = 1024
	// resultBytes is the payload per observation (five float64s, three bools).
	resultBytes = 5*8 + 3
	// populationDDOF leaves the variance denominator equal to the window length.
	populationDDOF = 0
	// sampleDDOF subtracts one degree of freedom from the variance denominator.
	sampleDDOF = 1
)

// validateOptions checks the explicit estimator in documented field order.
// It rejects invalid denominators and nonpositive or nonfinite multipliers.
//
// Implementation:
//   - Stage 1: Validate period and the positivity of P-DDOF without subtracting unchecked ints.
//   - Stage 2: Restrict DDOF to population or sample policy.
//   - Stage 3: Require a finite strictly positive multiplier.
//
// Inputs:
//   - opts is a value copy; no history access occurs here.
//
// Returns:
//   - nil for valid policy, otherwise a wrapped ErrInvalidOption.
//
// Determinism:
//   - Period, DDOF, Multiplier order; the first failing field is reported.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - do not clamp DDOF or choose a default for zero Multiplier.
func validateOptions(opts Options) error {
	// Compare before subtracting to avoid overflow with unvalidated integer options.
	if opts.Period < 1 || opts.Period <= opts.DDOF {
		return fmt.Errorf("period %d: %w", opts.Period, ErrInvalidOption)
	}
	// Reject every estimator other than the two supported denominator policies.
	if opts.DDOF != populationDDOF && opts.DDOF != sampleDDOF {
		return fmt.Errorf("ddof %d: %w", opts.DDOF, ErrInvalidOption)
	}
	// NaN bypasses ordinary ordered comparisons, so check it explicitly.
	if opts.Multiplier <= 0 || math.IsNaN(opts.Multiplier) || math.IsInf(opts.Multiplier, 0) {
		return fmt.Errorf("multiplier %g: %w", opts.Multiplier, ErrInvalidOption)
	}
	return nil // Every denominator and width precondition is now established.
}

// validateHistory scans even a history shorter than the requested period.
// The first non-finite value is rejected in input order, before any computation.
//
// Implementation:
//   - Stage 1: Traverse the entire history in increasing index order.
//   - Stage 2: Poll context at most pollStride observations apart and reject nonfinite cells.
//   - Stage 3: Poll again before handing control to allocation.
//
// Inputs:
//   - active non-nil ctx and read-only x; nil x is an empty history.
//
// Returns:
//   - nil, wrapped ErrNonFinite with the index, or ctx.Err().
//
// Determinism:
//   - first nonfinite index unless cancellation is observed earlier.
//
// Complexity:
//   - Time O(n), Space O(1).
//
// AI-Hints:
//   - warmup is an output condition, not permission to accept NaN or Inf.
func validateHistory(ctx context.Context, x []float64) error {
	for i, value := range x {
		// Poll at the beginning and at each fixed observation block boundary.
		if i%pollStride == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Report the first invalid observation, without sanitizing or mutating input.
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("x[%d]: %w", i, ErrNonFinite)
		}
	}
	return ctx.Err() // Also handles an empty history and the final partial block.
}

// allocateResult checks aggregate payload arithmetic before allocating channels.
// It creates detached slices with canonical zero/false warmup state.
//
// Implementation:
//   - Stage 1: Verify that n*resultBytes fits the Go int domain using division first.
//   - Stage 2: Allocate each numerical channel and mask independently.
//
// Inputs:
//   - n is len(x), hence nonnegative; period is deliberately not an input.
//
// Returns:
//   - a private *Result with eight non-nil slices, or nil and ErrOverflow.
//
// Determinism:
//   - all payloads and masks begin in their language-defined zero state.
//
// Complexity:
//   - Time O(n) for zeroed output, Space O(n) plus a fixed-size header.
//
// Notes:
//   - arithmetic checks do not claim to prevent runtime resource exhaustion (OOM).
//
// AI-Hints:
//   - never allocate Period entries before checking whether a full window exists.
func allocateResult(n int) (*Result, error) {
	// Division before multiplication checks the aggregate payload without overflow.
	if n > math.MaxInt/resultBytes {
		return nil, ErrOverflow
	}
	// Independent allocations prevent output channels and masks from aliasing each other.
	return &Result{
		Middle:         make([]float64, n), // Arithmetic center, masked until a full window.
		Upper:          make([]float64, n), // Independently rounded upper band.
		Lower:          make([]float64, n), // Independently rounded lower band.
		PercentB:       make([]float64, n), // Undefined position begins at positive zero.
		Bandwidth:      make([]float64, n), // Undefined relative width begins at positive zero.
		Valid:          make([]bool, n),    // Readiness shared only by the three bands.
		PercentBValid:  make([]bool, n),    // Readiness depends on exact dispersion.
		BandwidthValid: make([]bool, n),    // Readiness depends on exact mean sign.
	}, nil
}
