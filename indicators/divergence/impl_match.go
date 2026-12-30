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
// Space O(1) per pivot kind; no state survives a call.
type side struct {
	candidate    Point
	hasCandidate bool
	previous     Pair
	hasPrevious  bool
}

// canonical copies an admitted point and normalizes a signed zero level to +0.
// It never mutates the input array or alters nonzero values or coordinates.
// Time O(1), Space O(1); caller has already rejected nonfinite values.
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
// Inputs: validated context, ordered point streams, explicit policy.
// Returns: complete MatchResult or nil on context error or wrapped ErrRange.
// Determinism: ascending price index, then greatest eligible feature index of the same kind.
// Time O(p+f), Space O(1) auxiliary plus O(min(p,f)) ledger capacity.
// AI-Hints: never skip a blocked feature head, wait for a right-hand feature,
// or retain an old previous pair after an unmatched same-kind price.
func match(ctx context.Context, price, feature []Point, o Options) (*MatchResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Each match consumes one unique point from both inputs. The same capacity
	// bounds events because at most one event is published per successful pair.
	capacity := min(len(price), len(feature))
	r := &MatchResult{Pairs: make([]Pair, 0, capacity), Events: make([]Event, 0, capacity)}
	// Admission proves Peak=1 and Trough=2; subtract Peak to obtain exactly
	// two zero-based slots without coupling to the geometric Kind identifiers.
	var sides [int(pivots.Trough) - int(pivots.Peak) + 1]side
	j := 0 // Next feature not yet admitted on BOTH monotonic coordinates.
	for i, p := range price {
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
		r.Pairs = append(r.Pairs, pair)
		if s.hasPrevious {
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
