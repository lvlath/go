// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep admits explicit requests and output resource sizes.
// This file does not read ranks, allocate witness storage or change constraints.
package sweep

import (
	"math"

	"github.com/lvlath/go/market/orderbook"
)

const (
	// pollInterval bounds rank work between cancellation checks in each pass.
	pollInterval = 256
	// partByteSize is the conservative per-part payload bound on supported architectures.
	partByteSize = 32
)

// validateRequest admits the explicit policy after context and snapshot access.
// It preserves the observable error precedence even for multiple invalid fields.
//
// Implementation:
//   - Stage 1: check direction, then mandatory positive requested lots.
//   - Stage 2: admit basis points in [1, FullBPS] before any capacity arithmetic.
//   - Stage 3: check enabled/disabled limit consistency and then budget consistency.
//
// Behavior highlights:
//   - There is no default participation, inferred direction or normalization.
//   - Zero enabled budget is valid for Buy, but zero requested lots never are.
//
// Inputs:
//   - req: explicit Request by value, after successful snapshot admission.
//
// Returns:
//   - error: nil only when every field is admitted; req remains unchanged.
//
// Errors:
//   - ErrSide, ErrQuantity, ErrParticipation, ErrLimit, ErrBudget, in that order.
//
// Determinism:
//   - First failing field in the fixed sequence; no rank access or amount computation.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - Disabled fields must be zero; an enabled zero budget must not be normalized away.
func validateRequest(req Request) error {
	// Select the matching-side law before evaluating direction-dependent options.
	if req.Side != Buy && req.Side != Sell {
		return ErrSide
	}
	// Quantity is mandatory irrespective of the purchase budget.
	if req.Lots == 0 {
		return ErrQuantity
	}
	// The range is also the arithmetic precondition for safe participation.
	if req.ParticipationBPS == 0 || req.ParticipationBPS > FullBPS {
		return ErrParticipation
	}
	// Explicit flags must agree with the admitted price coordinate.
	if (req.UseLimit && req.LimitTick <= 0) || (!req.UseLimit && req.LimitTick != 0) {
		return ErrLimit
	}
	// Only Buy supports a nominal ceiling; zero is valid when enabled.
	if (req.UseBudget && req.Side != Buy) || (!req.UseBudget && req.BudgetTickLots != 0) {
		return ErrBudget
	}
	return nil
}

// admitParts proves exact-length witness allocation fits the declared resource domain.
// It bounds both the count and conservative byte payload before any allocation.
//
// Implementation:
//   - Stage 1: reject negative counts or counts above the owner's MaxLevels.
//   - Stage 2: compare against MaxInt/partByteSize instead of multiplying first.
//   - Stage 3: admit the count unchanged, including zero.
//
// Behavior highlights:
//   - At most 65536*32 bytes of positive-part payload on amd64; zero allocates no slice.
//
// Inputs:
//   - n: exact count from the first canonical walk, not the supplied side length.
//
// Returns:
//   - error: nil for a representable extent, ErrResource otherwise.
//
// Errors:
//   - ErrResource: negative, oversized or unrepresentable count/byte extent.
//
// Determinism:
//   - Pure size admission without allocation, clamping or changes to the witness.
//
// Complexity:
//   - Time O(1), Space O(1); no multiplication before proving its range.
//
// Notes:
//   - Valid immutable orderbook input cannot exceed MaxLevels; this guard is defensive.
//   - Runtime allocation failure is not a recoverable resource sentinel.
//
// AI-Hints:
//   - Do not allocate a full-side array when only a few positive parts are required.
func admitParts(n int) error {
	// Bound the count and prove n*partByteSize fits int without multiplying.
	if n < 0 || n > orderbook.MaxLevels || n > math.MaxInt/partByteSize {
		return ErrResource
	}
	return nil
}
