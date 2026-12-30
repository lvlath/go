// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence evaluates strict signed movements between consecutive matched pairs.
// This file is the sole source of geometric threshold decisions and arithmetic-range policy.
package divergence

import "github.com/lvlath/go/timeseries/pivots"

// signal evaluates two admitted consecutive pairs of the same pivot kind.
// It rejects excessive span before arithmetic and verifies both differences before comparisons.
// Implementation:
//   - Stage 1: admit the inclusive span in original price rows.
//   - Stage 2: compute both signed binary64 differences and check finiteness.
//   - Stage 3: apply strict signed thresholds and publish a detached witness if both pass.
//
// Inputs: earlier pair a, current pair b, and validated explicit policy o.
// Returns: Event and true for a witness; zero Event and false for an ordinary miss;
// ErrRange with no witness if a required difference is not finite.
// Determinism: exact binary64 subtraction and strict comparisons, without epsilon or normalization.
// Time O(1), Space O(1); the caller always replaces the previous pair on ordinary success.
// AI-Hints: do not short-circuit the numeric check on a failing price threshold,
// and do not compare pairs across an unmatched same-kind price.
func signal(a, b Pair, o Options) (Event, bool, error) {
	// Both indices are nonnegative and strictly increasing; subtraction is safe.
	if b.Price.Pivot.Index-a.Price.Pivot.Index > o.MaxSpan {
		return Event{}, false, nil
	}
	dp := b.Price.Pivot.Value - a.Price.Pivot.Value
	df := b.Feature.Pivot.Value - a.Feature.Pivot.Value
	// Evaluate both numeric domains before any threshold predicate; finite input
	// operands can still overflow to either signed infinity on subtraction.
	priceFinite, featureFinite := finite(dp), finite(df)
	if !priceFinite || !featureFinite {
		return Event{}, false, ErrRange
	}
	var k Kind // Zero means no geometric witness.
	if b.Price.Pivot.Kind == pivots.Peak {
		if dp > o.MinPriceMove && df < -o.MinFeatureMove {
			k = Bearish
		}
	} else if dp < -o.MinPriceMove && df > o.MinFeatureMove {
		// Admission guarantees that the only alternative kind is Trough.
		k = Bullish
	}
	if k == 0 {
		return Event{}, false, nil
	}
	// Pair delivery is nondecreasing with price order. Its maximum is b.KnownAt.
	return Event{First: a, Second: b, Kind: k, KnownAt: b.KnownAt}, true, nil
}
