// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic defines the ordered public admission and cooperative cancellation rules.
// This file checks resource bounds before any shape multiplication or solver allocation.
package logistic

import (
	"context"
	"math"
)

const (
	maxRows        = 1_000_000                   // Bound label payload and the number of real observations.
	maxCols        = 4096                        // Bound feature dimension and solver/gradient workspace.
	floatBytes     = 8                           // Byte size of a binary64 feature.
	maxMatrixBytes = 128 << 20                   // Maximum borrowed feature payload; fits signed 32-bit int.
	maxCells       = maxMatrixBytes / floatBytes // 16,777,216 elements, checked before multiplication.
	minL2          = 1e-12                       // Strictly positive slope curvature policy.
	maxL2          = 1e6                         // Maximum regularization in mean-loss units.
	minPrior       = 1e-9                        // Minimum nonzero mass in equivalent observation units.
	maxPrior       = 1e6                         // Maximum balanced prior mass.
	pollStride     = 1024                        // Maximum elements between cooperative cancellation checks in each scan.
)

// finite recognizes the supported feature and arithmetic domain.
// Both signs of zero and finite subnormals are admitted; NaN and infinities are not.
// Complexity: O(1) time and space.
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// checkContext gives missing context priority over its cancellation state.
// A non-nil context is queried before any other admission or model access.
// Complexity: O(1) context operations; returns ErrNilContext or the original context error.
func checkContext(ctx context.Context) error {
	if ctx == nil {
		return ErrNilContext
	}
	return ctx.Err()
}

// poll checks cancellation at the beginning of each bounded logical work block.
// Callers also check operation boundaries; polling is cooperative rather than a real-time deadline.
// Complexity: O(1) time and space per element.
func poll(ctx context.Context, i int) error {
	if i%pollStride == 0 {
		return ctx.Err()
	}
	return nil
}

// validatePlan checks the explicit statistical policy without completing defaults.
// A zero prior is permitted, whereas a zero L2 is not.
// Errors: ErrInvalidPlan on nonfinite or out-of-domain values.
// Complexity: O(1) time and space.
func validatePlan(p Plan) error {
	if !finite(p.L2) || p.L2 < minL2 || p.L2 > maxL2 || !finite(p.BalancedPriorMass) {
		return ErrInvalidPlan
	}
	if p.BalancedPriorMass != 0 && (p.BalancedPriorMass < minPrior || p.BalancedPriorMass > maxPrior) {
		return ErrInvalidPlan
	}
	return nil
}

// validateShape checks signed dimensions, byte-derived resource limits and slice lengths in that order.
// Division is safe after checking positive Cols, and multiplication occurs only within the admitted bound.
// Errors: ErrBadShape before resource checks for nonpositive dimensions; ErrResource before lengths.
// Complexity: O(1) time and space, no allocation.
func validateShape(d Data) error {
	if d.Rows < 1 || d.Cols < 1 {
		return ErrBadShape
	}
	// All admitted X byte sizes fit int on 32-bit and 64-bit Go. The label payload is <= maxRows bytes.
	// maxCols+1 <= 4097 bounds the ordinary workspace: the solver admits at most
	// (2*8+8) float vectors and 2*8 scalar slots, plus our four coefficient/gradient
	// vectors and a compensated accumulator (at most 24 bytes) per coordinate.
	// Their combined backing payload is at most 1,016,184 bytes, below signed 32-bit range.
	// A wide replay has at most 4097 rational headers and bounded binary64-derived
	// operand exponents; variable limb storage is separate from this ordinary payload proof.
	if d.Rows > maxRows || d.Cols > maxCols || d.Rows > maxCells/d.Cols {
		return ErrResource
	}
	if len(d.X) != d.Rows*d.Cols || len(d.Y) != d.Rows {
		return ErrBadShape
	}
	return nil
}

// validateRow admits finite features in ascending column order.
// It preserves the position of cancellation and nonfinite errors within the scan.
// Complexity: O(d) time, O(1) space; the row is read-only.
func validateRow(ctx context.Context, row []float64) error {
	for j, x := range row {
		if err := poll(ctx, j); err != nil {
			return err
		}
		if !finite(x) {
			return ErrNaNInf
		}
	}
	return nil
}

// validate admits a training sample and counts its positive labels.
// The single-class check follows every real row so it cannot mask malformed input.
// Implementation: context, plan, shape/resources, row labels then features, class domain, final cancellation.
// Returns: positive count on success; zero and original sentinel/context error on failure.
// Determinism: first failing row in input order, then left-to-right feature order.
// Complexity: O(n*d) time, O(1) space; no input copies.
// AI-Hints: do not scan all labels before features; per-row precedence is observable.
func validate(ctx context.Context, d Data, p Plan) (int, error) {
	if err := checkContext(ctx); err != nil {
		return 0, err
	}
	if err := validatePlan(p); err != nil {
		return 0, err
	}
	if err := validateShape(d); err != nil {
		return 0, err
	}
	k := 0
	for i, y := range d.Y {
		// Admission begins with the row label, before examining any of its features.
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if y > 1 {
			return 0, ErrLabel
		}
		k += int(y)
		if err := validateRow(ctx, d.X[i*d.Cols:(i+1)*d.Cols]); err != nil {
			return 0, err
		}
	}
	if (k == 0 || k == d.Rows) && p.BalancedPriorMass == 0 {
		return 0, ErrSingleClass
	}
	return k, ctx.Err()
}
