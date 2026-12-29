// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import (
	"context"
	"fmt"
	"math"
)

// poll bounds cancellation latency in logical operations, not wall-clock time.
func poll(ctx context.Context, i int) error {
	if i%pollInterval == 0 {
		return ctx.Err()
	}
	return nil
}
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// validateRows admits all payloads before allocation and accumulates exact totals.
func validateRows(ctx context.Context, rows []Observation) (Block, error) {
	var total Block
	if ctx == nil {
		return total, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return total, err
	}
	n := len(rows)
	if n == 0 {
		return total, ErrEmpty
	}
	if n > maxRows || n > math.MaxInt/(2*indexBytes+2*blockBytes) {
		return total, ErrResource
	}
	for i, r := range rows {
		if err := poll(ctx, i); err != nil {
			return Block{}, err
		}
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
		total.Total += r.Count
		total.Positives += uint64(r.Label) * r.Count
		total.Rows++
	}
	return total, ctx.Err()
}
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
func validateBlocks(ctx context.Context, blocks []Block, want Block) error {
	if len(blocks) == 0 || len(blocks) > want.Knots {
		return ErrInvariant
	}
	var got Block
	for i, b := range blocks {
		if err := poll(ctx, i); err != nil {
			return err
		}
		if !finite(b.Low) || !finite(b.High) || b.Low > b.High || b.Total == 0 || b.Positives > b.Total || b.Rows < 1 || b.Knots < 1 || b.Knots > b.Rows || uint64(b.Rows) > b.Total || (b.Knots == 1) != (b.Low == b.High) {
			return ErrInvariant
		}
		if i > 0 && (blocks[i-1].High >= b.Low || violates(blocks[i-1], b)) {
			return ErrInvariant
		}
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
