// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence validates explicit policy and monotonic confirmed-extrema streams.
// This file owns error precedence and preallocation admission, without modifying inputs.
package divergence

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/timeseries/pivots"
)

const (
	// pollInterval bounds logical cursor work between cancellation checks.
	pollInterval = 256
	// priceStream identifies the price input and second anchor of a range failure.
	priceStream = "price"
	// featureStream identifies a feature input admission failure.
	featureStream = "feature"
	// A 64-bit Go layout needs at most 32 bytes per pivots.Event (kind, padding,
	// two int64 coordinates and a float64), 40 per Point and 88 per Pair.
	// Event adds a kind, alignment padding and one int64 to two Pairs: 192 bytes.
	// These conservative bounds also cover the smaller 32-bit layouts. No unsafe
	// or reflection is needed. Reaudit if any of the participating types change.
	pairBytesUpperBound  = 88
	eventBytesUpperBound = 192
	resultBytesPerMatch  = pairBytesUpperBound + eventBytesUpperBound
	// Two 64-bit slice headers and one int occupy at most 56 bytes.
	resultHeaderBytesUpperBound = 56
)

// finite reports whether x belongs to the finite binary64 domain.
// Negative, subnormal and signed-zero values are admitted by this primitive.
//
// Implementation:
//   - Reject NaN and either infinity without changing the supplied value.
//
// Inputs:
//   - x: one binary64 value from admission or subtraction.
//
// Returns:
//   - true for any finite value; sign constraints belong to the policy validator.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// validate admits the complete operation before result allocation.
// It preserves context, options, budget, price and feature precedence.
//
// Implementation:
//   - Stage 1: reject a nil or canceled context, then validate every explicit option.
//   - Stage 2: admit combined input counts and the conservative result payload bound.
//   - Stage 3: scan price first, feature second, with periodic cancellation checks.
//
// Behavior highlights:
//   - Count admission uses subtraction; capacity admission uses division before multiplication.
//
// Inputs:
//   - ctx: cancellation boundary; p, f: borrowed ordered streams; o: value policy.
//
// Returns:
//   - nil only when both streams and the complete resource policy are admitted.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrOptions, ErrBudget, then the first scan failure.
//
// Determinism:
//   - Admission order is fixed; no sorting, copying, or arithmetic comparison occurs here.
//
// Complexity:
//   - Time O(p+f), Space O(1), including both scans.
//
// AI-Hints:
//   - Do not fuse validation with matching; an earlier arithmetic failure must not
//     mask an invalid later input point.
func validate(ctx context.Context, p, f []Point, o Options) error {
	if ctx == nil {
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// Each option is explicit; zero amplitude/lag is valid, zero span/budget is not.
	if o.MaxLag < 0 || o.MaxSpan <= 0 || o.MaxPoints <= 0 ||
		!finite(o.MinPriceMove) || o.MinPriceMove < 0 ||
		!finite(o.MinFeatureMove) || o.MinFeatureMove < 0 {
		return ErrOptions
	}
	// Recheck cancellation at the transition from option admission to budget admission.
	if err := ctx.Err(); err != nil {
		return err
	}
	// Subtract only after len(p) is admitted, preventing overflow of len(p)+len(f).
	// A feature can be selected once, so neither output ledger needs more than min(p,f).
	if len(p) > o.MaxPoints || len(f) > o.MaxPoints-len(p) ||
		min(len(p), len(f)) > (math.MaxInt-resultHeaderBytesUpperBound)/resultBytesPerMatch {
		return ErrBudget
	}
	// Each scan checks cancellation before visiting any rows, even an empty stream.
	if err := scan(ctx, p, priceStream); err != nil {
		return err
	}
	return scan(ctx, f, featureStream)
}

// scan checks an entire stream without copying or normalizing caller memory.
// Individual event validity precedes order at each row; stream order is never repaired.
//
// Implementation:
//   - Stage 1: check cancellation before scanning, including an empty stream.
//   - Stage 2: check the point's complete individual domain before comparing its predecessor.
//   - Stage 3: return nil only after every row passes; the next stage checks cancellation again.
//
// Behavior highlights:
//   - Individually valid equal-delivery rows are permitted; equal index or confirmation is not.
//
// Inputs:
//   - ctx: admitted context; points: borrowed stream; name: diagnostic stream identifier.
//
// Returns:
//   - nil on successful validation without allocating or retaining caller storage.
//
// Errors:
//   - ctx.Err(), wrapped ErrEvent or wrapped ErrOrder with the offending input position.
//
// Determinism:
//   - The first failed row in ascending input order wins; point validity precedes order.
//
// Complexity:
//   - Time O(n), Space O(1); cancellation is polled every pollInterval rows.
//
// AI-Hints:
//   - Do not repair the stream by sorting or drop masked rows to manufacture monotonicity.
func scan(ctx context.Context, points []Point, name string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	for i, p := range points {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		e := p.Pivot
		// Validate each point before comparing it with the previous one.
		if (e.Kind != pivots.Peak && e.Kind != pivots.Trough) || e.Index < 0 ||
			e.KnownAt <= e.Index || p.AvailableAt < e.KnownAt || !finite(e.Value) {
			return fmt.Errorf("%s[%d]: kind=%d index=%d confirmed=%d available=%d value=%g: %w",
				name, i, e.Kind, e.Index, e.KnownAt, p.AvailableAt, e.Value, ErrEvent)
		}
		if i > 0 {
			prev := points[i-1]
			// Both strict coordinate laws are needed for a valid monotonic head;
			// delivery ties are valid because callers supply complete groups.
			if e.Index <= prev.Pivot.Index || e.KnownAt <= prev.Pivot.KnownAt || p.AvailableAt < prev.AvailableAt {
				return fmt.Errorf("%s[%d]: index=%d confirmed=%d available=%d after index=%d confirmed=%d available=%d: %w",
					name, i, e.Index, e.KnownAt, p.AvailableAt,
					prev.Pivot.Index, prev.Pivot.KnownAt, prev.AvailableAt, ErrOrder)
			}
		}
	}
	return nil
}
