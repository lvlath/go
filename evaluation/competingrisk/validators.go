// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package competingrisk

import (
	"context"
	"fmt"
	"math"
)

// Payload sizes follow Go's current 32/64-bit scalar alignment rules. On
// 32-bit ports with stricter 64-bit alignment, use the conservative padded bound.
const (
	subjectBytes = 16
	pointBytes64 = 64
)

func validateBudget(n, limit int) error {
	if limit <= 0 || limit > maxSubjects || n < 0 || n > limit {
		return ErrBudget
	}
	// Use a conservative 64-bit layout on all ports, avoiding unsafe and reflect.
	// Check combined payload by division before either allocation.
	maxInt := int(^uint(0) >> 1)
	return validatePayload(n, maxInt)
}

func validatePayload(n, maxInt int) error {
	if n > maxInt/(subjectBytes+pointBytes64) {
		return ErrBudget
	}
	return nil
}
func poll(ctx context.Context, i int) error {
	if i%pollInterval == 0 {
		return ctx.Err()
	}
	return nil
}
func validateRows(ctx context.Context, rows []Subject) error {
	for i, r := range rows {
		if err := poll(ctx, i); err != nil {
			return err
		}
		if r.Duration < 0 {
			return fmt.Errorf("row %d: %w", i, ErrTime)
		}
		if r.Cause < First || r.Cause > Censor {
			return fmt.Errorf("row %d: %w", i, ErrCause)
		}
	}
	return nil
}
func validProbability(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) && x >= 0 }
func validateNumeric(s, f1, f2 float64, m int) error {
	if m < 1 || !validProbability(s) || !validProbability(f1) || !validProbability(f2) || math.Abs((s+f1)+f2-1) > residualFactor*(float64(m)+1)*epsilon {
		return ErrNumeric
	}
	return nil
}
