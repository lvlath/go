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

// validateRequest preserves the observable request-error precedence.
// Implementation: side -> positive lots -> bps -> limit -> budget.
// Inputs: an explicit value request after successful snapshot admission.
// Returns: nil only for a completely admitted policy; no defaults are applied.
// Complexity: O(1) time and space, no allocation.
// AI-Hints: disabled fields must be zero; enabled zero budget is valid.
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

// admitParts proves count and byte representability before allocation.
// Inputs: exact positive-part count from the first canonical walk.
// Returns: ErrResource for negative, oversized or unrepresentable output extent.
// Complexity: O(1) time and space; no multiplication before proving its range.
// Notes: valid orderbook input cannot exceed MaxLevels; this is a defensive boundary.
func admitParts(n int) error {
	// Bound the count and prove n*partByteSize fits int without multiplying.
	if n < 0 || n > orderbook.MaxLevels || n > math.MaxInt/partByteSize {
		return ErrResource
	}
	return nil
}
