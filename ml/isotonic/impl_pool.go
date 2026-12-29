// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import (
	"context"
	"math/bits"
)

// violates compares exact cross-products, including equality, in two words.
func violates(a, b Block) bool {
	ah, al := bits.Mul64(a.Positives, b.Total)
	bh, bl := bits.Mul64(b.Positives, a.Total)
	return ah > bh || (ah == bh && al >= bl)
}

// pool groups identical scores before pushing a knot and collapsing violations.
// Each push and each removal occurs at most once per knot.
func pool(ctx context.Context, rows []Observation, order []int) ([]Block, int, error) {
	if len(order) != len(rows) {
		return nil, 0, ErrInvariant
	}
	stack := make([]Block, 0, len(rows))
	knots, merges := 0, 0
	for i := 0; i < len(order); {
		if err := poll(ctx, i); err != nil {
			return nil, 0, err
		}
		idx := order[i]
		if idx < 0 || idx >= len(rows) {
			return nil, 0, ErrInvariant
		}
		s := canonicalScore(rows[idx].Score)
		b := Block{Low: s, High: s, Knots: 1}
		for i < len(order) {
			if err := poll(ctx, i); err != nil {
				return nil, 0, err
			}
			idx = order[i]
			if idx < 0 || idx >= len(rows) {
				return nil, 0, ErrInvariant
			}
			r := rows[idx]
			if r.Score != s {
				if r.Score < s {
					return nil, 0, ErrInvariant
				}
				break
			}
			if r.Count > maxWeight-b.Total || r.Label > 1 {
				return nil, 0, ErrInvariant
			}
			b.Total += r.Count
			b.Positives += uint64(r.Label) * r.Count
			b.Rows++
			i++
		}
		if len(stack) == cap(stack) {
			return nil, 0, ErrInvariant
		}
		stack = append(stack, b)
		knots++
		for len(stack) > 1 {
			j := len(stack) - 1
			l, r := stack[j-1], stack[j]
			if !violates(l, r) {
				break
			}
			if err := poll(ctx, merges); err != nil {
				return nil, 0, err
			}
			merges++
			if r.Total > maxWeight-l.Total || r.Rows > len(rows)-l.Rows || r.Knots > len(rows)-l.Knots {
				return nil, 0, ErrInvariant
			}
			l.High = r.High
			l.Total += r.Total
			l.Positives += r.Positives
			l.Rows += r.Rows
			l.Knots += r.Knots
			stack[j-1] = l
			stack = stack[:j]
		}
	}
	return stack, knots, ctx.Err()
}
