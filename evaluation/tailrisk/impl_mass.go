// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk computes exact empirical rank and atomic tail mass.
// This file verifies integer bounds before publication and binary64 rounding.
package tailrisk

import (
	"context"
	"math/big"
)

// mass constructs the exact rank, tail and boundary witnesses using local integers.
// The only binary64 conversion occurs after exact bounds have been checked.
func mass(ctx context.Context, x []int64, level Level) (Result, error) {
	n := len(x)
	var count, a, b, rank, rem, one big.Int
	count.SetInt64(int64(n))
	a.SetUint64(uint64(level.Numerator))
	b.SetUint64(uint64(level.Denominator))
	one.SetInt64(1)
	rank.Mul(&count, &a)
	rank.QuoRem(&rank, &b, &rem)
	if rem.Sign() != 0 {
		rank.Add(&rank, &one)
	}
	if rank.Sign() <= 0 || rank.Cmp(&count) > 0 {
		return Result{}, errInvariant
	}
	r := int(rank.Int64())
	v := x[r-1]
	m, c := 0, 0
	var sum, term big.Int
	for i, loss := range x {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return Result{}, err
			}
		}
		if loss > v {
			m++
			sum.Add(&sum, term.SetInt64(loss))
		} else if loss == v {
			c++
		}
	}
	var tail, boundary, limit, numerator, lower, upper big.Int
	tail.Sub(&b, &a)
	tail.Mul(&tail, &count)
	boundary.Mul(&b, term.SetInt64(int64(m)))
	boundary.Sub(&tail, &boundary)
	limit.Mul(&b, term.SetInt64(int64(c)))
	numerator.Mul(&b, &sum)
	term.Mul(&boundary, term.SetInt64(v))
	numerator.Add(&numerator, &term)
	lower.Mul(&tail, term.SetInt64(v))
	upper.Mul(&tail, term.SetInt64(x[n-1]))
	// Validate all related mass and convexity witnesses before division.
	if m > n-r || m+c < n-r+1 || x[0] > v ||
		tail.Sign() <= 0 || boundary.Sign() < 0 || boundary.Cmp(&limit) > 0 ||
		numerator.Cmp(&lower) < 0 || numerator.Cmp(&upper) > 0 {
		return Result{}, errInvariant
	}
	var exact big.Rat
	exact.SetFrac(&numerator, &tail)
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	es, _ := exact.Float64()
	// An exact zero is rounded to positive zero by Rat.Float64.
	return Result{Level: level, N: n, Defined: true, Rank: r, VaR: v, StrictlyWorse: m, Tied: c, TailMass: tail.String(), BoundaryMass: boundary.String(), ESNumerator: exact.Num().String(), ESDenominator: exact.Denom().String(), ES: es}, nil
}
