// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import (
	"context"
	"math"
)

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func checkContext(ctx context.Context) error {
	if ctx == nil {
		return ErrNilContext
	}
	return ctx.Err()
}
func validate(ctx context.Context, d Data, p Plan) (int, error) {
	if e := checkContext(ctx); e != nil {
		return 0, e
	}
	if !finite(p.L2) || p.L2 < 1e-12 || p.L2 > 1e6 || !finite(p.BalancedPriorMass) || (p.BalancedPriorMass != 0 && (p.BalancedPriorMass < 1e-9 || p.BalancedPriorMass > 1e6)) {
		return 0, ErrInvalidPlan
	}
	if d.Rows < 1 || d.Cols < 1 {
		return 0, ErrBadShape
	}
	// Divide before multiplying; the bounded product also fits 32-bit byte sizing.
	if d.Rows > 1000000 || d.Cols > 4096 || d.Rows > 16777216/d.Cols {
		return 0, ErrResource
	}
	if len(d.X) != d.Rows*d.Cols || len(d.Y) != d.Rows {
		return 0, ErrBadShape
	}
	k := 0
	for i, y := range d.Y {
		if e := ctx.Err(); e != nil {
			return 0, e
		}
		if y > 1 {
			return 0, ErrLabel
		}
		k += int(y)
		for j, x := range d.X[i*d.Cols : (i+1)*d.Cols] {
			if j%1024 == 0 {
				if e := ctx.Err(); e != nil {
					return 0, e
				}
			}
			if !finite(x) {
				return 0, ErrNaNInf
			}
		}
	}
	if (k == 0 || k == d.Rows) && p.BalancedPriorMass == 0 {
		return 0, ErrSingleClass
	}
	return k, ctx.Err()
}
