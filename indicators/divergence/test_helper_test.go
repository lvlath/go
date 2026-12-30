// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence_test verifies public artifacts with a deliberately independent exhaustive oracle.
// The oracle scans all features per price and explicitly retires records; it never shares the production cursor.
package divergence_test

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/timeseries/pivots"
)

const oracleSeed int64 = 540014

// point constructs a value record on the original row axis with explicit delivery.
func point(k pivots.Kind, i, known, available int64, value float64) divergence.Point {
	return divergence.Point{Pivot: pivots.Event{Kind: k, Index: i, KnownAt: known, Value: value}, AvailableAt: available}
}

// peak constructs a strict maximum with one-row confirmation and immediate delivery.
func peak(i int64, value float64) divergence.Point { return point(pivots.Peak, i, i+1, i+1, value) }

// trough is the same coordinate convention for a strict minimum.
func trough(i int64, value float64) divergence.Point { return point(pivots.Trough, i, i+1, i+1, value) }

// policy fixes an explicit general-purpose fixture policy, never a library default.
func policy() divergence.Options {
	return divergence.Options{MaxLag: 2, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 1024}
}

// golden returns new independent fixtures, including a delayed third feature.
func golden() ([]divergence.Point, []divergence.Point) {
	return []divergence.Point{point(pivots.Peak, 4, 6, 6, 100), point(pivots.Peak, 9, 11, 12, 103), point(pivots.Peak, 14, 16, 16, 107), point(pivots.Peak, 19, 21, 21, 111)},
		[]divergence.Point{point(pivots.Peak, 3, 4, 5, 72), point(pivots.Peak, 8, 9, 12, 67), point(pivots.Peak, 13, 14, 17, 60), point(pivots.Peak, 18, 19, 20, 56)}
}

// mustErrorIs checks error identity without parsing diagnostics as protocol.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v want errors.Is(...,%v)", err, target)
	}
}

// mustMatch invokes the public canonical operation and checks successful structural invariants.
func mustMatch(t *testing.T, p, f []divergence.Point, o divergence.Options) *divergence.MatchResult {
	t.Helper()
	r, err := divergence.Match(context.Background(), p, f, o)
	if err != nil || r.IsNil() {
		t.Fatalf("Match: result=%v err=%v", r, err)
	}
	if r.Pairs == nil || r.Events == nil || len(r.Pairs)+r.Unmatched != len(p) {
		t.Fatalf("invalid ledger shape: %+v", r)
	}
	return r
}

// mustFail verifies the all-or-nothing result and the public error classification.
func mustFail(t *testing.T, ctx context.Context, p, f []divergence.Point, o divergence.Options, want error) {
	t.Helper()
	r, err := divergence.Match(ctx, p, f, o)
	mustErrorIs(t, err, want)
	if !r.IsNil() {
		t.Fatalf("partial artifact on failure: %+v", r)
	}
}

// mustCounts checks the two ledgers and explicit miss counter independently.
func mustCounts(t *testing.T, r *divergence.MatchResult, pairs, events, misses int) {
	t.Helper()
	if len(r.Pairs) != pairs || len(r.Events) != events || r.Unmatched != misses {
		t.Fatalf("counts=(%d,%d,%d), want=(%d,%d,%d); result=%+v", len(r.Pairs), len(r.Events), r.Unmatched, pairs, events, misses, r)
	}
}

// samePoint checks all discrete fields and exact binary64 bits, including signed zero.
func samePoint(a, b divergence.Point) bool {
	return a.Pivot.Kind == b.Pivot.Kind && a.Pivot.Index == b.Pivot.Index && a.Pivot.KnownAt == b.Pivot.KnownAt && a.AvailableAt == b.AvailableAt && math.Float64bits(a.Pivot.Value) == math.Float64bits(b.Pivot.Value)
}

// samePair checks both source records and the publication coordinate.
func samePair(a, b divergence.Pair) bool {
	return samePoint(a.Price, b.Price) && samePoint(a.Feature, b.Feature) && a.KnownAt == b.KnownAt
}

// sameEvent checks all four anchors and the geometric and temporal witness.
func sameEvent(a, b divergence.Event) bool {
	return samePair(a.First, b.First) && samePair(a.Second, b.Second) && a.Kind == b.Kind && a.KnownAt == b.KnownAt
}

// mustEqual compares complete ordered artifacts without reflection or approximate comparisons.
func mustEqual(t *testing.T, got, want *divergence.MatchResult) {
	t.Helper()
	mustCounts(t, got, len(want.Pairs), len(want.Events), want.Unmatched)
	for i, p := range want.Pairs {
		if !samePair(got.Pairs[i], p) {
			t.Fatalf("pair[%d]=%+v want=%+v", i, got.Pairs[i], p)
		}
	}
	for i, e := range want.Events {
		if !sameEvent(got.Events[i], e) {
			t.Fatalf("event[%d]=%+v want=%+v", i, got.Events[i], e)
		}
	}
}

// oracle performs exhaustive matching for individually valid finite fixtures.
// Its explicit retired set and backward price-history search are independent of
// production candidate/anchor state. Tests use bounded values to avoid range errors.
// Time O(p*f+p*p), Space O(p+f), intentionally unsuitable for the production path.
func oracle(p, f []divergence.Point, o divergence.Options) *divergence.MatchResult {
	r := &divergence.MatchResult{Pairs: []divergence.Pair{}, Events: []divergence.Event{}}
	retired := make([]bool, len(f))
	// Track the actual match outcome at each original price position, including misses.
	byPrice := make([]*divergence.Pair, len(p))
	for i, price := range p {
		best := -1
		for j, feature := range f {
			if retired[j] || feature.Pivot.Kind != price.Pivot.Kind || feature.AvailableAt > price.AvailableAt || feature.Pivot.Index > price.Pivot.Index || price.Pivot.Index-feature.Pivot.Index > o.MaxLag {
				continue
			}
			if best < 0 || feature.Pivot.Index > f[best].Pivot.Index {
				best = j
			}
		}
		if best < 0 {
			r.Unmatched++
			continue
		}
		// Explicit retirement across the entire set, rather than candidate overwrite.
		for j, feature := range f {
			if feature.Pivot.Kind == price.Pivot.Kind && feature.Pivot.Index <= f[best].Pivot.Index {
				retired[j] = true
			}
		}
		feature := f[best]
		if price.Pivot.Value == 0 {
			price.Pivot.Value = math.Abs(price.Pivot.Value)
		}
		if feature.Pivot.Value == 0 {
			feature.Pivot.Value = math.Abs(feature.Pivot.Value)
		}
		pair := divergence.Pair{Price: price, Feature: feature, KnownAt: max(price.AvailableAt, feature.AvailableAt)}
		byPrice[i] = &pair
		r.Pairs = append(r.Pairs, pair)
		// The immediately preceding price of this kind defines adjacency, whether matched or not.
		for j := i - 1; j >= 0; j-- {
			if p[j].Pivot.Kind != price.Pivot.Kind {
				continue
			}
			a := byPrice[j]
			if a == nil || price.Pivot.Index-a.Price.Pivot.Index > o.MaxSpan {
				break
			}
			dp := price.Pivot.Value - a.Price.Pivot.Value
			df := feature.Pivot.Value - a.Feature.Pivot.Value
			// Sign and absolute magnitude are tested independently from the kernel's signed inequalities.
			if math.Abs(dp) > o.MinPriceMove && math.Abs(df) > o.MinFeatureMove {
				var k divergence.Kind
				switch {
				case price.Pivot.Kind == pivots.Peak && dp > 0 && df < 0:
					k = divergence.Bearish
				case price.Pivot.Kind == pivots.Trough && dp < 0 && df > 0:
					k = divergence.Bullish
				}
				if k != 0 {
					r.Events = append(r.Events, divergence.Event{First: *a, Second: pair, Kind: k, KnownAt: max(a.KnownAt, pair.KnownAt)})
				}
			}
			break
		}
	}
	return r
}

// randomStream generates ordered independent coordinates, delayed groups, both kinds and signed zeros.
// No sorting or invalid-row filtering is used, so every generated fixture preserves its original grid.
func randomStream(rng *rand.Rand, n int) []divergence.Point {
	out := make([]divergence.Point, n)
	var i, k, a int64
	for j := range out {
		i += int64(1 + rng.Intn(4))
		k = max(k+1, i+int64(1+rng.Intn(5)))
		a = max(a, k+int64(rng.Intn(9)))
		kind := pivots.Peak
		if rng.Intn(2) == 0 {
			kind = pivots.Trough
		}
		v := float64(rng.Intn(31) - 15)
		if v == 0 {
			v = math.Copysign(0, -1)
		}
		out[j] = point(kind, i, k, a, v)
	}
	return out
}

// stepContext provides deterministic cancellation at a selected Err observation.
// It closes the real parent Done channel via CancelFunc, satisfying context semantics.
// The test owns it in one goroutine, so no timers or scheduler races are needed.
type stepContext struct {
	context.Context
	cancel      context.CancelFunc
	calls, stop int
}

// Err increments the logical observation counter and delegates to the real context.
func (c *stepContext) Err() error {
	c.calls++
	if c.calls == c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

// episode builds independently confirmed same-kind extrema for an engineered feed.
// Prices are four rows apart, feature extrema one row to their left, and the price
// confirmation shoulder is two rows. The caller supplies the feature levels in
// their own units; omitted opposite-kind points are not missing source rows.
func episode(kind pivots.Kind, start int64, prices, features []float64) ([]divergence.Point, []divergence.Point) {
	const stride, leftLag, priceShoulder, featureShoulder, featureDelivery = 4, 1, 2, 1, 2
	p, f := make([]divergence.Point, len(prices)), make([]divergence.Point, len(features))
	for i, v := range prices {
		j := start + stride*int64(i)
		p[i] = point(kind, j, j+priceShoulder, j+priceShoulder, v)
	}
	for i, v := range features {
		j := start + stride*int64(i) - leftLag
		f[i] = point(kind, j, j+featureShoulder, j+featureDelivery, v)
	}
	return p, f
}
