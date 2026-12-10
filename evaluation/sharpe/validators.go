// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe owns admission of context, options, shape and finite operands.
// Checks preserve error precedence without allocating or normalizing caller data.
package sharpe

import (
	"context"
	"math"
)

// cancellationStride bounds the number of observed pairs between context polls.
const cancellationStride = 1024

// minimumObservations is the common defined-domain threshold for both DDOF policies.
const minimumObservations = 2

// finite reports whether x is in the signed finite binary64 input domain.
// Signed zero and subnormal values are admitted; NaN and both infinities are not.
// Complexity: Time O(1), Space O(1).
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) // No clipping or epsilon.
}

// validate admits the batch boundary before any input indexing or exact arithmetic.
// The scan validates values separately, in ascending pair order.
// Implementation:
//   - Stage 1: reject nil context, then an already canceled/deadline context.
//   - Stage 2: validate explicit DDOF and K.
//   - Stage 3: require equal lengths, including nil/empty equivalence at length zero.
//
// Errors: ErrNilContext, ctx.Err(), ErrInvalidOption, ErrShape in that order.
// Determinism: fixed guard order; no caller mutations.
// Complexity: Time O(1), Space O(1).
// AI-Hints: a missing nonempty counterpart is a shape failure, not a zero rate.
func validate(ctx context.Context, r, rf []float64, o Options) error {
	if ctx == nil { // Never invoke methods on an absent interface.
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil { // Preserve the context's original error identity.
		return err
	}
	// Validate policy before shape, so insufficient data cannot hide a malformed option.
	if (o.DDOF != DDOFPopulation && o.DDOF != DDOFSample) || !finite(o.PeriodsPerYear) || o.PeriodsPerYear < 0 {
		return ErrInvalidOption
	}
	if len(r) != len(rf) { // Establish safe paired indexing for the entire scan.
		return ErrShape
	}
	return nil
}
