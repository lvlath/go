// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence matches admitted points using two monotonic cursors.
// This file owns candidate dominance, permanent retirement and independent anchor chains.
package divergence

import (
	"context"
	"fmt"

	"github.com/lvlath/go/timeseries/pivots"
)

// side stores the latest eligible feature and the previous successful price pair.
// The flags distinguish absence from a zero-valued level; all records are value copies.
//
// Implementation:
//   - Replace the candidate only with a later admitted feature of this kind.
//   - On selection, clear candidate presence; on a miss, clear only this comparison chain.
//   - Store each successful pair as the next comparison anchor.
//
// Complexity:
//   - Space O(1) per kind; no state survives a call.
//
// AI-Hints:
//   - Candidate presence and comparison-anchor presence are different states.
//     Do not reset the other kind when a price has no correspondence.
type side struct {
	candidate    Point // Latest admitted, not yet consumed feature of this kind.
	hasCandidate bool  // False after permanent consumption or expiry.
	previous     Pair  // Last successful pair in the uninterrupted same-kind chain.
	hasPrevious  bool  // False after a same-kind miss; other kinds do not affect it.
}

// canonical copies an admitted point and normalizes a signed zero level to +0.
// It never mutates the input array or alters nonzero values or coordinates.
//
// Implementation:
//   - Receive a value copy, replace either signed zero with literal positive zero, and return.
//
// Inputs:
//   - p: individually admitted point; coordinates and kind are already valid.
//
// Returns:
//   - A detached Point with all fields except the possible zero sign unchanged.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - Normalize the copy, never the caller's input slice.
func canonical(p Point) Point {
	if p.Pivot.Value == 0 {
		p.Pivot.Value = 0
	}
	return p
}

// match executes the sole pairing kernel on fully admitted, immutable streams.
// It emits a complete detached artifact or discards all intermediate work on failure.
// Implementation:
//   - Stage 1: check cancellation and allocate at most min(p,f) entries per ledger.
//   - Stage 2: advance price and feature cursors, keep the latest candidate of each kind,
//     consume it once, and update or reset the corresponding comparison anchor.
//   - Stage 3: check cancellation before publishing.
//
// Behavior highlights:
//   - A single feature cursor is shared, but comparison and candidate states are per kind.
//   - No pair or event is visible to the caller before the final cancellation check.
//
// Inputs:
//   - ctx: admitted context; price, feature: read-only, fully validated original-row streams.
//   - o: explicit validated policy, including the output capacity admission proof.
//
// Returns:
//   - *MatchResult: complete detached ledgers, or nil on every error.
//
// Errors:
//   - ctx.Err(): observed cancellation; ErrRange: required nonfinite difference,
//     wrapped with the second price's input position and original row.
//
// Determinism:
//   - Ascending price index, then greatest eligible feature index of the same kind.
//
// Complexity:
//   - Time O(p+f), Space O(1) auxiliary plus O(min(p,f)) ledger capacity.
//
// Notes:
//   - Index and availability monotonicity are required independently; neither alone suffices.
//
// AI-Hints:
//   - Never skip a blocked feature head, wait for a right-hand feature,
//     or retain an old previous pair after an unmatched same-kind price.
func match(ctx context.Context, price, feature []Point, o Options) (*MatchResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Each match consumes one unique point from both inputs. The same capacity
	// bounds events because at most one event is published per successful pair.
	capacity := min(len(price), len(feature))
	r := &MatchResult{Pairs: make([]Pair, 0, capacity), Events: make([]Event, 0, capacity)}
	// The pivot kind contract fixes Peak=1 and Trough=2; admission rejects other kinds.
	// Subtract Peak to obtain exactly
	// two zero-based slots without coupling to the geometric Kind identifiers.
	var sides [int(pivots.Trough) - int(pivots.Peak) + 1]side
	j := 0 // Next feature not yet admitted on BOTH monotonic coordinates.
	for i, p := range price {
		// Poll the price cursor even when no feature can advance.
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Both feature coordinates are monotonic. A head blocked by either
		// Index or AvailableAt excludes every subsequent feature for this price.
		// The inclusive tests admit equal-delivery groups up to this price index.
		for j < len(feature) {
			f := feature[j]
			if f.Pivot.Index > p.Pivot.Index || f.AvailableAt > p.AvailableAt {
				break
			}
			// Poll the feature cursor independently; one price may admit a long prefix.
			if j%pollInterval == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			// A later eligible same-kind feature dominates all earlier ones:
			// it has smaller lag and wins the maximal-index selection. No queue
			// or backward scan is needed, even before eventual retirement.
			s := &sides[int(f.Pivot.Kind)-int(pivots.Peak)]
			s.candidate = canonical(f)
			s.hasCandidate = true
			j++
		}
		s := &sides[int(p.Pivot.Kind)-int(pivots.Peak)]
		// The cursor proves candidate.Index <= p.Index, so this subtraction
		// cannot overflow int64. An expired candidate will never become fresh.
		if !s.hasCandidate || p.Pivot.Index-s.candidate.Pivot.Index > o.MaxLag {
			s.hasCandidate = false
			s.hasPrevious = false // A miss breaks this kind, not the opposite chain.
			r.Unmatched++
			continue
		}
		// Feature availability cannot exceed the current price's availability.
		// Therefore the max of the two delivery coordinates is p.AvailableAt.
		pair := Pair{Price: canonical(p), Feature: s.candidate, KnownAt: p.AvailableAt}
		// Consume permanently; all earlier features of this kind were already
		// dominated. The cursor never goes backward and no later price can reuse it.
		s.hasCandidate = false
		r.Pairs = append(r.Pairs, pair) // Capacity was admitted; this append cannot grow the ledger.
		if s.hasPrevious {
			// A previous same-kind pair survived every intervening same-kind price.
			event, ok, err := signal(s.previous, pair, o)
			if err != nil {
				return nil, fmt.Errorf("%s[%d] index=%d: %w", priceStream, i, p.Pivot.Index, err)
			}
			if ok {
				r.Events = append(r.Events, event)
			}
		}
		// A span reset or failed threshold still establishes the next anchor.
		// Do not compare only against the most recent signaling pair.
		s.previous = pair
		s.hasPrevious = true
	}
	// Nothing is published if cancellation is observed before the return boundary.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r, nil
}
