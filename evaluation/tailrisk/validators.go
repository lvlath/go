// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk validates context, confidence and combined workspace size.
// This file reduces equivalent levels before any kernel allocation.
package tailrisk

import "context"

// admit validates the context, fraction and size in observable precedence order.
// Euclid's algorithm canonicalizes equivalent fractions without allocations.
func admit(ctx context.Context, level Level, n int) (Level, error) {
	if ctx == nil {
		return Level{}, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return Level{}, err
	}
	if level.Numerator == 0 || level.Numerator >= level.Denominator {
		return Level{}, ErrLevel
	}
	if err := checkSize(n); err != nil {
		return Level{}, err
	}
	a, b := level.Numerator, level.Denominator
	for b != 0 {
		a, b = b, a%b
	}
	return Level{level.Numerator / a, level.Denominator / a}, nil
}

// checkSize admits both arrays together without multiplying an unchecked count.
func checkSize(n int) error {
	if n > maxInt/workBytes {
		return ErrSize
	}
	return nil
}
