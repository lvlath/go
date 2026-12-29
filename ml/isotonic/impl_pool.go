// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic implements the exact adjacent-violator stack.
// This file owns group formation, fraction ordering and bounded stack reduction.
package isotonic

import (
	"context"
	"math/bits"
)

// violates reports a nonincreasing pair of exact positive/total fractions.
// Both totals are positive; products are at most 2^106 and fit in two uint64 words.
// Complexity: O(1) time and space; compare high words before low words.
// AI-Hints: equal rounded probabilities are not necessarily equal fractions.
func violates(a, b Block) bool {
	ah, al := bits.Mul64(a.Positives, b.Total)
	bh, bl := bits.Mul64(b.Positives, a.Total)
	return ah > bh || (ah == bh && al >= bl)
}

// pool groups identical scores before pushing a knot and collapsing violations.
// Each push and each removal occurs at most once per knot.
// Inputs: admitted rows and stable index permutation from orderRows.
// Returns: working stack, distinct knot count, or nil/zero on cancellation or inconsistency.
// Determinism: group by ascending score, then merge the last two blocks until strictly increasing.
// Complexity: O(n) time and O(n) working payload; no extra knot array.
// AI-Hints: do not append ungrouped equal-score observations directly to the stack.
func pool(ctx context.Context, rows []Observation, order []int) ([]Block, int, error) {
	if len(order) != len(rows) {
		return nil, 0, ErrInvariant
	}
	stack := make([]Block, 0, len(rows))
	// Share a work counter across consumed rows and stack merges.
	knots, work := 0, 0
	for i := 0; i < len(order); {
		// Inspect the first coordinate of the next group before constructing its block.
		idx := order[i]
		if idx < 0 || idx >= len(rows) {
			return nil, 0, ErrInvariant
		}
		s := canonicalScore(rows[idx].Score)
		if !finite(s) {
			return nil, 0, ErrInvariant
		}
		b := Block{Low: s, High: s, Knots: 1}
		// A stable permutation must have strictly increasing original indices within each tie.
		previous := -1
		for i < len(order) {
			if err := poll(ctx, work); err != nil {
				return nil, 0, err
			}
			idx = order[i]
			if idx < 0 || idx >= len(rows) {
				return nil, 0, ErrInvariant
			}
			r := rows[idx]
			// Distinct groups must strictly increase; a smaller coordinate signals corrupted ordering.
			if !finite(r.Score) {
				return nil, 0, ErrInvariant
			}
			if r.Score != s {
				if r.Score < s {
					return nil, 0, ErrInvariant
				}
				break
			}
			if idx <= previous || r.Count == 0 || r.Count > maxWeight-b.Total || r.Label > 1 {
				return nil, 0, ErrInvariant
			}
			// The remaining budget proves additions cannot overflow, and P<=T.
			previous = idx
			b.Total += r.Count
			b.Positives += uint64(r.Label) * r.Count
			b.Rows++
			i++
			work++
		}
		// At most one push per distinct score; a full stack before a push is impossible.
		if len(stack) == cap(stack) {
			return nil, 0, ErrInvariant
		}
		stack = append(stack, b)
		knots++
		// Collapse equal or descending exact frequencies until the new tail is valid.
		for len(stack) > 1 {
			j := len(stack) - 1
			l, r := stack[j-1], stack[j]
			if !violates(l, r) {
				break
			}
			if err := poll(ctx, work); err != nil {
				return nil, 0, err
			}
			work++
			if r.Total > maxWeight-l.Total || r.Rows > len(rows)-l.Rows || r.Knots > len(rows)-l.Knots {
				return nil, 0, ErrInvariant
			}
			// Preserve the outer endpoints and add all four sufficient counters.
			l.High = r.High
			l.Total += r.Total
			l.Positives += r.Positives
			l.Rows += r.Rows
			l.Knots += r.Knots
			stack[j-1] = l
			stack = stack[:j]
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	return stack, knots, nil
}
