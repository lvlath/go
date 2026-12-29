// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package competingrisk

import (
	"context"
	"math"
)

type compensated struct{ sum, correction float64 }

func (a *compensated) add(x float64) float64 {
	// Neumaier retains the low-order residual even when the incoming term is larger.
	t := a.sum + x
	if math.Abs(a.sum) >= math.Abs(x) {
		a.correction += (a.sum - t) + x
	} else {
		a.correction += (x - t) + a.sum
	}
	a.sum = t
	return a.sum + a.correction
}
func product(a, b float64) (float64, error) {
	v := a * b
	if !validProbability(v) || (a > 0 && b > 0 && v == 0) {
		return 0, ErrNumeric
	}
	return v, nil
}
func buildCurve(ctx context.Context, rows []Subject, m int) ([]Point, error) {
	points := make([]Point, 0, m)
	y := len(rows)
	s := 1.0
	var f1, f2 compensated
	for i := 0; i < len(rows); {
		p, next, err := group(ctx, rows, i)
		if err != nil {
			return nil, err
		}
		p.AtRisk = y
		// Subtract only after validating counts, avoiding overflow in their sum.
		if y <= 0 || p.FirstCount < 0 || p.FirstCount > y || p.SecondCount < 0 || p.SecondCount > y-p.FirstCount || p.Censored < 0 || p.Censored > y-p.FirstCount-p.SecondCount {
			return nil, ErrNumeric
		}
		rem := y - p.FirstCount - p.SecondCount
		// Both increments use the SAME survival before the event transition.
		a, err := product(s, float64(p.FirstCount)/float64(y))
		if err != nil {
			return nil, err
		}
		b, err := product(s, float64(p.SecondCount)/float64(y))
		if err != nil {
			return nil, err
		}
		p.FirstCIF = f1.add(a)
		p.SecondCIF = f2.add(b)
		switch {
		case rem == y: // Censor-only group: preserve survival bit for bit.
		case rem == 0:
			s = 0 // Complete absorption: exact positive zero.
		default:
			s, err = product(s, float64(rem)/float64(y))
			if err != nil {
				return nil, err
			}
		}
		p.Survival = s
		if err := validateNumeric(s, p.FirstCIF, p.SecondCIF, len(points)+1); err != nil {
			return nil, err
		}
		// Censors leave only after the common denominator has served both causes.
		y = rem - p.Censored
		points = append(points, p)
		i = next
	}
	if y != 0 {
		return nil, ErrNumeric
	}
	return points, nil
}
