// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic admits external data and verifies private publication state.
// This file owns sentinel precedence, arithmetic bounds and cancellation polling.
package isotonic

import (
	"context"
	"fmt"
	"math"
)

// poll checks cancellation at the start and at each fixed logical-work interval.
// Inputs: active context and a nonnegative work index; errors preserve ctx.Err().
// Complexity: O(1) per call; there is no real-time latency guarantee.
func poll(ctx context.Context, i int) error {
	if i%pollInterval == 0 {
		return ctx.Err()
	}
	return nil
}

// finite admits the full finite binary64 score domain, including both zeros.
// Time and space O(1); no score is clipped or rescaled.
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// validateRows admits all payloads before allocation and accumulates exact totals.
// Inputs: context and borrowed original-order rows; returns an independent summary or error.
// Errors: context, shape and byte admission precede per-row score, label, count, total checks.
// Complexity: O(n) time and O(1) extra space.
// AI-Hints: check remaining weight before adding; do not accumulate rounded frequencies.
func validateRows(ctx context.Context, rows []Observation) (Block, error) {
	var total Block
	if ctx == nil {
		return total, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return total, err
	}
	// Check shape and worst-case working/retained payload before reading any row.
	n := len(rows)
	if n == 0 {
		return total, ErrEmpty
	}
	// Division-based admission avoids overflowing int in the byte estimate.
	if n > maxRows || n > math.MaxInt/(2*indexBytes+2*blockBytes) {
		return total, ErrResource
	}
	for i, r := range rows {
		if err := poll(ctx, i); err != nil {
			return Block{}, err
		}
		// Row precedence is observable even when several fields are invalid.
		var err error
		switch {
		case !finite(r.Score):
			err = ErrNaNInf
		case r.Label > 1:
			err = ErrLabel
		case r.Count == 0 || r.Count > maxWeight:
			err = ErrWeight
		case r.Count > maxWeight-total.Total:
			err = ErrResource
		}
		if err != nil {
			return Block{}, fmt.Errorf("row %d: %w", i, err)
		}
		// Count and Label were admitted, so both accumulators stay within maxWeight.
		total.Total += r.Count
		total.Positives += uint64(r.Label) * r.Count
		total.Rows++
	}
	return total, ctx.Err()
}

// validatePrediction checks explicit policies before inspecting the score.
// Returns ErrPolicy or ErrNaNInf; receiver and range admission belong to Predict.
// Time and space O(1).
func validatePrediction(s float64, m Interpolation, b Boundary) error {
	if (m != StepLeft && m != Linear) || (b != Reject && b != Clamp) {
		return ErrPolicy
	}
	if !finite(s) {
		return ErrNaNInf
	}
	return nil
}

// validateBlocks checks local bounds and conservation before publication.
// Inputs: private pooled blocks and independent admitted totals, with the unique knot count.
// Errors: ErrInvariant for any malformed, nonmonotone or nonconserving structure; ctx.Err on cancellation.
// Complexity: O(B) time and O(1) extra space; no rounded comparisons.
// AI-Hints: retain this check even when every production stack operation is expected to preserve the laws.
func validateBlocks(ctx context.Context, blocks []Block, want Block) error {
	// Verify summary shape before any residual subtraction.
	if !validCounts(want) || len(blocks) == 0 || len(blocks) > want.Knots {
		return ErrInvariant
	}
	var got Block
	for i, b := range blocks {
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Each block must represent positive support and a consistent inclusive interval.
		if !validCounts(b) || !finite(b.Low) || !finite(b.High) || b.Low > b.High || (b.Knots == 1) != (b.Low == b.High) || (b.Low == 0 && math.Signbit(b.Low)) || (b.High == 0 && math.Signbit(b.High)) {
			return ErrInvariant
		}
		// Neither overlapping coordinates nor nonincreasing exact fractions may survive pooling.
		if i > 0 && (blocks[i-1].High >= b.Low || violates(blocks[i-1], b)) {
			return ErrInvariant
		}
		// Every residual is nonnegative from the preceding iteration. Reject before adding.
		if b.Total > want.Total-got.Total || b.Positives > want.Positives-got.Positives || b.Rows > want.Rows-got.Rows || b.Knots > want.Knots-got.Knots {
			return ErrInvariant
		}
		got.Total += b.Total
		got.Positives += b.Positives
		got.Rows += b.Rows
		got.Knots += b.Knots
	}
	if got.Total != want.Total || got.Positives != want.Positives || got.Rows != want.Rows || got.Knots != want.Knots {
		return ErrInvariant
	}
	return ctx.Err()
}

// validCounts verifies the sufficient statistics independently of score endpoints.
// It checks signed bounds before converting Rows to uint64 and before residual subtraction.
// Returns true exactly for positive support within the admitted resource domains.
// Complexity: O(1) time and space; used for both the global summary and each block.
func validCounts(b Block) bool {
	return b.Total > 0 && b.Total <= maxWeight && b.Positives <= b.Total &&
		b.Rows > 0 && b.Rows <= maxRows && b.Knots > 0 && b.Knots <= b.Rows && uint64(b.Rows) <= b.Total
}
