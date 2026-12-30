// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence_test anchors causal matching, retirement and independent chains.
// Every operation is invoked through the public facade; exact witnesses are compared by field.
package divergence_test

import (
	"context"
	"math"
	"math/rand"
	"sync"
	"testing"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/timeseries/pivots"
)

// TestGolden verifies the specified witness and three independent countervariations.
func TestGolden(t *testing.T) {
	p, f := golden()
	o := policy()
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 3, 1, 1)
	for i, want := range []int64{6, 12, 21} {
		if r.Pairs[i].KnownAt != want {
			t.Fatalf("pair[%d] availability=%d want=%d", i, r.Pairs[i].KnownAt, want)
		}
	}
	e := r.Events[0]
	if e.Kind != divergence.Bearish || e.KnownAt != 12 || e.First.Price.Pivot.Index != 4 || e.Second.Price.Pivot.Index != 9 || e.Second.Feature.Pivot.Value-e.First.Feature.Pivot.Value != -5 {
		t.Fatalf("golden=%+v", e)
	}
	mustEqual(t, r, oracle(p, f, o))
	t.Run("late", func(t *testing.T) {
		p, f := golden()
		f[1].AvailableAt = 13
		mustCounts(t, mustMatch(t, p, f, o), 2, 0, 2)
	})
	t.Run("strict", func(t *testing.T) { o := o; o.MinFeatureMove = 5; mustCounts(t, mustMatch(t, p, f, o), 3, 0, 1) })
	t.Run("mirror", func(t *testing.T) {
		p, f := golden()
		for _, s := range [][]divergence.Point{p, f} {
			for i := range s {
				s[i].Pivot.Kind = pivots.Trough
				s[i].Pivot.Value = -s[i].Pivot.Value
			}
		}
		r := mustMatch(t, p, f, o)
		mustCounts(t, r, 3, 1, 1)
		if r.Events[0].Kind != divergence.Bullish || r.Events[0].KnownAt != 12 {
			t.Fatal(r.Events)
		}
	})
}

// TestLagBoundary distinguishes inclusive lag, zero lag and right-hand exclusion.
func TestLagBoundary(t *testing.T) {
	for _, tc := range []struct {
		name  string
		f     int64
		lag   int64
		pairs int
	}{{"inside", 4, 2, 1}, {"edge", 3, 2, 1}, {"expired", 2, 2, 0}, {"right", 6, 2, 0}, {"same", 5, 0, 1}, {"zero-left", 4, 0, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			o := policy()
			o.MaxLag = tc.lag
			p := []divergence.Point{point(pivots.Peak, 5, 6, 10, 10)}
			f := []divergence.Point{point(pivots.Peak, tc.f, tc.f+1, 10, 5)}
			mustCounts(t, mustMatch(t, p, f, o), tc.pairs, 0, 1-tc.pairs)
		})
	}
	// Near the maximum int64 axis no timestamp arithmetic or addition is necessary.
	o := policy()
	o.MaxLag = math.MaxInt64
	o.MaxSpan = math.MaxInt64
	p := []divergence.Point{peak(math.MaxInt64-1, 1)}
	f := []divergence.Point{peak(0, 0)}
	mustCounts(t, mustMatch(t, p, f, o), 1, 0, 0)
}

// TestRetired proves both one-use selection and retirement of older same-kind points.
func TestRetired(t *testing.T) {
	o := policy()
	o.MaxLag = 10
	p := []divergence.Point{peak(5, 10), peak(6, 14), peak(7, 20)}
	for _, f := range [][]divergence.Point{{peak(4, 10)}, {peak(2, 20), peak(4, 10)}} {
		r := mustMatch(t, p, f, o)
		mustCounts(t, r, 1, 0, 2)
		if r.Pairs[0].Feature.Pivot.Index != 4 {
			t.Fatal(r.Pairs)
		}
	}
}

// TestLateFeature proves a delayed feature is retained for a later eligible price, not backdated.
func TestLateFeature(t *testing.T) {
	o := policy()
	o.MaxLag = 4
	p := []divergence.Point{peak(4, 100), peak(6, 103), peak(8, 107)}
	f := []divergence.Point{peak(3, 70), point(pivots.Peak, 5, 6, 8, 62)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 2, 0, 1)
	if r.Pairs[1].Feature.Pivot.Index != 5 || r.Pairs[1].Price.Pivot.Index != 8 {
		t.Fatal(r.Pairs)
	}
}

// TestSpanReset verifies exact span inclusion and anchor replacement after excessive span.
func TestSpanReset(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	o.MaxSpan = 5
	p := []divergence.Point{peak(2, 100), peak(7, 103), peak(13, 106), peak(18, 109)}
	f := []divergence.Point{peak(2, 80), peak(7, 75), peak(13, 70), peak(18, 65)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 4, 2, 0)
	if r.Events[0].Second.Price.Pivot.Index != 7 || r.Events[1].First.Price.Pivot.Index != 13 {
		t.Fatal(r.Events)
	}
}

// TestEqualDeliveryGroup checks all admissible equal-time features and successive equal-time prices.
func TestEqualDeliveryGroup(t *testing.T) {
	o := policy()
	o.MaxLag = 5
	p := []divergence.Point{point(pivots.Peak, 4, 5, 10, 100), point(pivots.Peak, 6, 7, 10, 104)}
	f := []divergence.Point{point(pivots.Peak, 2, 3, 10, 80), point(pivots.Peak, 4, 5, 10, 76), point(pivots.Peak, 6, 7, 10, 71)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 2, 1, 0)
	if r.Pairs[0].Feature.Pivot.Index != 4 || r.Pairs[1].Feature.Pivot.Index != 6 || r.Events[0].KnownAt != 10 {
		t.Fatal(r)
	}
}

// TestPeakTroughIsolation proves that a miss on either kind does not reset the other kind.
func TestPeakTroughIsolation(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	o.MaxSpan = 10
	p := []divergence.Point{peak(2, 100), trough(3, 90), peak(4, 103), trough(5, 85), peak(6, 108), trough(7, 80), peak(8, 111), trough(9, 76)}
	f := []divergence.Point{peak(2, 70), trough(3, 20), trough(5, 24), peak(6, 61), peak(8, 55), trough(9, 32)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 6, 2, 2)
	if r.Events[0].Kind != divergence.Bullish || r.Events[1].Kind != divergence.Bearish {
		t.Fatal(r.Events)
	}
	mustEqual(t, r, oracle(p, f, o))
}

// TestMissingBreak checks that an ordinary non-signal also replaces its anchor.
func TestMissingBreak(t *testing.T) {
	o := policy()
	o.MaxLag = 0
	p := []divergence.Point{peak(2, 100), peak(4, 101), peak(6, 103), peak(8, 110), peak(10, 115), peak(12, 118)}
	f := []divergence.Point{peak(2, 80), peak(4, 75), peak(6, 74), peak(10, 65), peak(12, 60)}
	r := mustMatch(t, p, f, o)
	mustCounts(t, r, 5, 1, 1)
	if r.Events[0].First.Price.Pivot.Index != 10 {
		t.Fatal(r.Events)
	}
}

// TestAlias checks input bits, result independence, event/pair separation and typed nil access.
func TestAlias(t *testing.T) {
	p, f := golden()
	o := policy()
	p[0].Pivot.Value = math.Copysign(0, -1)
	f[0].Pivot.Value = math.Copysign(0, -1)
	r := mustMatch(t, p, f, o)
	if !math.Signbit(p[0].Pivot.Value) || !math.Signbit(f[0].Pivot.Value) || math.Signbit(r.Pairs[0].Price.Pivot.Value) || math.Signbit(r.Pairs[0].Feature.Pivot.Value) {
		t.Fatal("signed zero copy law")
	}
	p[0].Pivot.Value = 99
	f[0].Pivot.Value = 88
	if r.Pairs[0].Price.Pivot.Value != 0 || r.Pairs[0].Feature.Pivot.Value != 0 {
		t.Fatal("input alias")
	}
	p, f = golden()
	r = mustMatch(t, p, f, o)
	fresh := mustMatch(t, p, f, o)
	e, ok := r.At(0)
	if !ok || !sameEvent(e, fresh.Events[0]) {
		t.Fatal("At")
	}
	e.First.Price.Pivot.Value = 7
	r.Pairs[0].Price.Pivot.Value = 8
	if r.Events[0].First.Price.Pivot.Value != 100 {
		t.Fatal("event aliases pair or At")
	}
	r.Events[0].First.Price.Pivot.Value = 9
	mustEqual(t, mustMatch(t, p, f, o), fresh)
	var nilResult *divergence.MatchResult
	var nilable interface{ IsNil() bool } = nilResult
	if !nilable.IsNil() || (&divergence.MatchResult{}).IsNil() {
		t.Fatal("nilable")
	}
	for _, tc := range []struct {
		r *divergence.MatchResult
		i int
	}{{nilResult, 0}, {r, -1}, {r, len(r.Events)}, {&divergence.MatchResult{}, 0}} {
		if e, ok := tc.r.At(tc.i); ok || e != (divergence.Event{}) {
			t.Fatal("invalid At")
		}
	}
}

// TestOracle compares randomized full artifacts with exhaustive set retirement and history search.
func TestOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(oracleSeed))
	for trial := 0; trial < 1500; trial++ {
		p, f := randomStream(rng, rng.Intn(48)), randomStream(rng, rng.Intn(48))
		o := policy()
		o.MaxLag = int64(rng.Intn(15))
		o.MaxSpan = int64(1 + rng.Intn(30))
		o.MinPriceMove = float64(rng.Intn(5))
		o.MinFeatureMove = float64(rng.Intn(5))
		mustEqual(t, mustMatch(t, p, f, o), oracle(p, f, o))
	}
}

// TestPrefix cuts complete delivery groups and compares all pairs, events and misses by exact bits.
func TestPrefix(t *testing.T) {
	rng := rand.New(rand.NewSource(oracleSeed + 1))
	for trial := 0; trial < 200; trial++ {
		p, f := randomStream(rng, 40), randomStream(rng, 55)
		o := policy()
		o.MaxLag = 12
		o.MaxSpan = 30
		full := mustMatch(t, p, f, o)
		for _, cut := range []int64{0, 10, 25, 50, 90, 200} {
			pn, fn := 0, 0
			for pn < len(p) && p[pn].AvailableAt <= cut {
				pn++
			}
			for fn < len(f) && f[fn].AvailableAt <= cut {
				fn++
			}
			prefix := mustMatch(t, p[:pn], f[:fn], o)
			q, e := 0, 0
			for q < len(full.Pairs) && full.Pairs[q].KnownAt <= cut {
				q++
			}
			for e < len(full.Events) && full.Events[e].KnownAt <= cut {
				e++
			}
			mustEqual(t, prefix, &divergence.MatchResult{Pairs: full.Pairs[:q], Events: full.Events[:e], Unmatched: pn - q})
		}
	}
}

// TestConcurrentIndependentCalls uses shared read-only inputs and disjoint result ownership.
func TestConcurrentIndependentCalls(t *testing.T) {
	p, f := golden()
	o := policy()
	want := mustMatch(t, p, f, o)
	type outcome struct {
		r   *divergence.MatchResult
		err error
	}
	results := make(chan outcome, 16)
	var wg sync.WaitGroup
	for i := 0; i < cap(results); i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, e := divergence.Match(context.Background(), p, f, o)
			results <- outcome{r, e}
		}()
	}
	wg.Wait()
	close(results)
	for result := range results {
		if result.err != nil || result.r.IsNil() {
			t.Fatal(result.err)
		}
		mustEqual(t, result.r, want)
		result.r.Pairs[0].Price.Pivot.Value = 1
	}
}

// TestFuturePerturbation verifies a different valid future on the same committed prefix.
// Replacing future values and kinds cannot affect already available evidence.
func TestFuturePerturbation(t *testing.T) {
	p, f := golden()
	o := policy()
	prefix := mustMatch(t, p[:2], f[:2], o)
	p[2].Pivot.Kind, p[3].Pivot.Kind = pivots.Trough, pivots.Trough
	f[2].Pivot.Kind, f[3].Pivot.Kind = pivots.Trough, pivots.Trough
	p[2].Pivot.Value, p[3].Pivot.Value = -5, -12
	f[2].Pivot.Value, f[3].Pivot.Value = -7, 0
	full := mustMatch(t, p, f, o)
	mustEqual(t, prefix, &divergence.MatchResult{Pairs: full.Pairs[:len(prefix.Pairs)], Events: full.Events[:len(prefix.Events)], Unmatched: 0})
}

// FuzzMatchOracle bounds generated shapes while varying delays, kinds, lags and strict thresholds.
// The independent exhaustive reference is exercised on every accepted input.
func FuzzMatchOracle(f *testing.F) {
	f.Add(int64(1), uint8(25), uint8(27), uint8(4), uint8(9), uint8(1), uint8(2))
	f.Add(oracleSeed, uint8(0), uint8(30), uint8(0), uint8(1), uint8(0), uint8(0))
	f.Add(int64(-1), uint8(63), uint8(63), uint8(12), uint8(30), uint8(4), uint8(4))
	f.Fuzz(func(t *testing.T, seed int64, pn, fn, lag, span, pm, fm uint8) {
		const shapeLimit = 64
		rng := rand.New(rand.NewSource(seed))
		p, features := randomStream(rng, int(pn)%shapeLimit), randomStream(rng, int(fn)%shapeLimit)
		o := divergence.Options{MaxLag: int64(lag), MaxSpan: int64(span) + 1, MinPriceMove: float64(pm), MinFeatureMove: float64(fm), MaxPoints: len(p) + len(features) + 1}
		mustEqual(t, mustMatch(t, p, features, o), oracle(p, features, o))
	})
}
