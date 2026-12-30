//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package main demonstrates an auditable closed-bar price/RSI confirmation pipeline.
// Run from the module root with go run examples/confirmed_extrema.go.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/indicators/rsi"
	"github.com/lvlath/go/timeseries/pivots"
)

const (
	period           = 5   // Wilder changes, deliberately short for an inspectable replay.
	shoulder         = 1   // Original rows on each side of an extremum.
	minimumPriceMove = 0.5 // Normalized quote units.
	minimumRSIMove   = 0.5 // RSI points, not a relative percentage.
	maximumSpan      = 12  // Original rows between same-kind price anchors.
	fixtureBudget    = 256 // Combined admitted confirmed-extrema records.
)

// bar distinguishes an observed finalized close from a missing or open row.
// The value of an unclosed row is never used as an input observation.
type bar struct {
	close  float64
	closed bool
}

// observations is an engineered intraday risk-monitoring fixture, not historical market data.
// Increasing high levels alternate with deepening retracements and a later recovery.
// The first row is missing; the final row is an unclosed quote. The original axis
// includes both, and RSI is computed only inside the single admitted closed session.
func observations() []bar {
	return []bar{
		{0, false},
		{100, true}, {101, true}, {99, true}, {102, true}, {100, true},
		{104, true}, {101, true}, {105, true}, {100, true}, {106, true},
		{101, true}, {107, true}, {99, true}, {108, true}, {99, true},
		{109, true}, {98, true}, {110, true}, {98, true}, {111, true},
		{100, true}, {112, true}, {102, true}, {113, true}, {101, true},
		{114, true}, {100, true}, {115, true}, {103, true}, {116, true},
		{104, true}, {117, true}, {106, true}, {118, true}, {104, true},
		{119, true}, {105, true}, {120, true},
		{122, false},
	}
}

// replayResult retains the admitted pivot ledgers and the canonical matching result.
// Source and feature validity remain on the original row axis.
type replayResult struct {
	price, feature         []divergence.Point
	matched                *divergence.MatchResult
	firstReady, closedRows int
}

// session locates exactly one contiguous run of finalized observations.
// A second run must be processed separately, not compressed across a missing row.
// Time O(n), Space O(1). The returned end is exclusive.
func session(rows []bar) (start, end int, err error) {
	start = -1
	for i, row := range rows {
		if !row.closed {
			continue
		}
		if start < 0 {
			start, end = i, i
		}
		if i != end {
			return 0, 0, fmt.Errorf("gap before closed row %d: split sessions", i)
		}
		end++
	}
	if start < 0 {
		return 0, 0, fmt.Errorf("no closed session")
	}
	return start, end, nil
}

// windowOracle enumerates all complete strict-extremum windows independently of pivots.
// It never uses a monotonic queue, never accepts a masked row, and never tests an
// incomplete right shoulder. Time O(n*(Left+Right+1)), Space O(number of extrema).
func windowOracle(values []float64, valid []bool, o pivots.Options) []pivots.Event {
	out := make([]pivots.Event, 0)
	for i := o.Left; i < len(values)-o.Right; i++ {
		peak, trough := valid[i], valid[i]
		for j := i - o.Left; j <= i+o.Right; j++ {
			if !valid[j] {
				peak, trough = false, false
				break
			}
			if j == i {
				continue
			}
			peak = peak && values[i] > values[j]
			trough = trough && values[i] < values[j]
		}
		var kind pivots.Kind
		if peak {
			kind = pivots.Peak
		} else if trough {
			kind = pivots.Trough
		} else {
			continue
		}
		v := values[i]
		if v == 0 {
			v = 0
		}
		out = append(out, pivots.Event{Kind: kind, Index: int64(i), KnownAt: int64(i + o.Right), Value: v})
	}
	return out
}

// verifyPivots checks every coordinate, kind and numeric bit against the window oracle.
// A mismatched event count or a final incomplete window fails the whole scenario.
func verifyPivots(name string, values []float64, valid []bool, o pivots.Options, got []pivots.Event) error {
	want := windowOracle(values, valid, o)
	if len(got) != len(want) {
		return fmt.Errorf("%s pivot count %d, expected %d", name, len(got), len(want))
	}
	for i, e := range want {
		g := got[i]
		if g.Kind != e.Kind || g.Index != e.Index || g.KnownAt != e.KnownAt || math.Float64bits(g.Value) != math.Float64bits(e.Value) {
			return fmt.Errorf("%s pivot %d differs from complete-window oracle", name, i)
		}
	}
	return nil
}

// points attaches actual delivery to confirmed events for a synchronous closed-row replay.
// The local feature computation and the complete group are delivered on KnownAt here;
// real asynchronous transport must supply separately observed availability instead.
func points(events []pivots.Event) []divergence.Point {
	out := make([]divergence.Point, len(events))
	for i, e := range events {
		out[i] = divergence.Point{Pivot: e, AvailableAt: e.KnownAt}
	}
	return out
}

// verifyExactPairs independently checks exact-index matching and the event ledger.
// MaxLag is zero in this scenario, so unique feature indices remove candidate competition.
// An exhaustive feature search and backward same-kind price lookup provide a reference
// independent of the production cursors and saved-anchor state. Time O(p*f+p*p).
func verifyExactPairs(p, f []divergence.Point, o divergence.Options, got *divergence.MatchResult) error {
	if o.MaxLag != 0 {
		return fmt.Errorf("reference requires exact index policy")
	}
	pairs := make([]divergence.Pair, 0)
	events := make([]divergence.Event, 0)
	byPrice := make([]*divergence.Pair, len(p))
	for i, price := range p {
		for _, feature := range f {
			if price.Pivot.Index != feature.Pivot.Index || price.Pivot.Kind != feature.Pivot.Kind || feature.AvailableAt > price.AvailableAt {
				continue
			}
			pair := divergence.Pair{Price: price, Feature: feature, KnownAt: max(price.AvailableAt, feature.AvailableAt)}
			pairs = append(pairs, pair)
			byPrice[i] = &pair
			break
		}
		b := byPrice[i]
		if b == nil {
			continue
		}
		for j := i - 1; j >= 0; j-- {
			if p[j].Pivot.Kind != price.Pivot.Kind {
				continue
			}
			a := byPrice[j]
			if a == nil || b.Price.Pivot.Index-a.Price.Pivot.Index > o.MaxSpan {
				break
			}
			dp := b.Price.Pivot.Value - a.Price.Pivot.Value
			df := b.Feature.Pivot.Value - a.Feature.Pivot.Value
			var k divergence.Kind
			if math.Abs(dp) > o.MinPriceMove && math.Abs(df) > o.MinFeatureMove {
				if price.Pivot.Kind == pivots.Peak && dp > 0 && df < 0 {
					k = divergence.Bearish
				}
				if price.Pivot.Kind == pivots.Trough && dp < 0 && df > 0 {
					k = divergence.Bullish
				}
			}
			if k != 0 {
				events = append(events, divergence.Event{First: *a, Second: *b, Kind: k, KnownAt: max(a.KnownAt, b.KnownAt)})
			}
			break
		}
	}
	if got.IsNil() || len(got.Pairs) != len(pairs) || len(got.Events) != len(events) || got.Unmatched != len(p)-len(pairs) {
		return fmt.Errorf("match oracle shape mismatch")
	}
	for i, want := range pairs {
		if got.Pairs[i] != want {
			return fmt.Errorf("pair %d differs from exact-index oracle", i)
		}
	}
	for i, want := range events {
		e, ok := got.At(i)
		if !ok || e != want {
			return fmt.Errorf("event %d differs from geometry oracle", i)
		}
	}
	return nil
}

// replay builds aligned masks, detects both sets of pivots and matches only a single
// continuous, feature-ready session. It independently checks each artifact before
// returning. The primary library path is O(n+p+f); the window and pair oracles
// deliberately cost more and are used solely for this executable verification.
func replay(ctx context.Context, rows []bar, o divergence.Options) (*replayResult, error) {
	start, end, err := session(rows)
	if err != nil {
		return nil, err
	}
	prices := make([]float64, len(rows))
	for i, row := range rows {
		prices[i] = row.close
	}
	indicator, err := rsi.Compute(prices[start:end], rsi.Options{Period: period})
	if err != nil {
		return nil, err
	}
	// Re-expand into the original grid. The initial gap, RSI warmup, and open row
	// all retain their positions; none is turned into an observed zero feature.
	featureValues := make([]float64, len(rows))
	featureValid := make([]bool, len(rows))
	priceValid := make([]bool, len(rows))
	copy(featureValues[start:end], indicator.Values)
	copy(featureValid[start:end], indicator.Valid)
	firstReady := -1
	for i := start; i < end; i++ {
		priceValid[i] = rows[i].closed && featureValid[i]
		if priceValid[i] && firstReady < 0 {
			firstReady = i
		}
	}
	po := pivots.Options{Left: shoulder, Right: shoulder}
	pricePivots, err := pivots.DetectResult(ctx, prices, priceValid, po)
	if err != nil {
		return nil, err
	}
	featurePivots, err := pivots.DetectResult(ctx, featureValues, featureValid, po)
	if err != nil {
		return nil, err
	}
	if err = verifyPivots("price", prices, priceValid, po, pricePivots.Events); err != nil {
		return nil, err
	}
	if err = verifyPivots("RSI", featureValues, featureValid, po, featurePivots.Events); err != nil {
		return nil, err
	}
	p, f := points(pricePivots.Events), points(featurePivots.Events)
	matched, err := divergence.Match(ctx, p, f, o)
	if err != nil {
		return nil, err
	}
	if err = verifyExactPairs(p, f, o, matched); err != nil {
		return nil, err
	}
	return &replayResult{price: p, feature: f, matched: matched, firstReady: firstReady, closedRows: end - start}, nil
}

// verifyPrefix repeats the full RSI-to-pair pipeline at one original row cutoff.
// It compares complete pairs and events, rather than a count-only readiness check.
func verifyPrefix(ctx context.Context, rows []bar, cut int, o divergence.Options, full *replayResult) (*replayResult, error) {
	prefix, err := replay(ctx, rows[:cut+1], o)
	if err != nil {
		return nil, err
	}
	pi, ei := 0, 0
	for _, pair := range full.matched.Pairs {
		if pair.KnownAt <= int64(cut) {
			if pi >= len(prefix.matched.Pairs) || prefix.matched.Pairs[pi] != pair {
				return nil, fmt.Errorf("pair prefix changed at cutoff %d", cut)
			}
			pi++
		}
	}
	for _, event := range full.matched.Events {
		if event.KnownAt <= int64(cut) {
			if ei >= len(prefix.matched.Events) || prefix.matched.Events[ei] != event {
				return nil, fmt.Errorf("event prefix changed at cutoff %d", cut)
			}
			ei++
		}
	}
	if pi != len(prefix.matched.Pairs) || ei != len(prefix.matched.Events) || prefix.matched.Unmatched != len(prefix.price)-pi {
		return nil, fmt.Errorf("prefix ledger counts changed at cutoff %d", cut)
	}
	return prefix, nil
}

// run reports evidence availability, checks the first match at j-1, j, and j+1,
// and delays one actual feature publication to demonstrate causal withdrawal.
// All assertions precede the PASS marker; a failed witness produces a nonzero exit.
func run() error {
	ctx := context.Background()
	rows := observations()
	o := divergence.Options{MaxLag: 0, MaxSpan: maximumSpan, MinPriceMove: minimumPriceMove, MinFeatureMove: minimumRSIMove, MaxPoints: fixtureBudget}
	full, err := replay(ctx, rows, o)
	if err != nil {
		return err
	}
	if len(full.matched.Pairs) < 12 || len(full.matched.Events) == 0 {
		return fmt.Errorf("fixture must exhibit at least 12 pairs and a divergence")
	}
	first := full.matched.Pairs[0]
	j := int(first.KnownAt)
	if j < 1 || j+1 >= len(rows) {
		return fmt.Errorf("first confirmation lacks adjacent cutoffs")
	}
	fmt.Printf("rows=%d finalized=%d first RSI ready=%d\n", len(rows), full.closedRows, full.firstReady)
	fmt.Printf("pivots price=%d RSI=%d pairs=%d misses=%d witnesses=%d\n", len(full.price), len(full.feature), len(full.matched.Pairs), full.matched.Unmatched, len(full.matched.Events))
	for _, cut := range []int{j - 1, j, j + 1} {
		prefix, err := verifyPrefix(ctx, rows, cut, o, full)
		if err != nil {
			return err
		}
		want := cut >= j
		if (len(prefix.matched.Pairs) > 0) != want {
			return fmt.Errorf("first match readiness at %d", cut)
		}
		fmt.Printf("cut=%d first pair ready=%t pairs=%d\n", cut, want, len(prefix.matched.Pairs))
	}
	e, ok := full.matched.At(0)
	if !ok {
		return fmt.Errorf("missing first witness")
	}
	fmt.Printf("first witness kind=%d price rows=%d,%d known=%d price move=%.2f RSI move=%.2f\n", e.Kind, e.First.Price.Pivot.Index, e.Second.Price.Pivot.Index, e.KnownAt, e.Second.Price.Pivot.Value-e.First.Price.Pivot.Value, e.Second.Feature.Pivot.Value-e.First.Feature.Pivot.Value)
	// Delay precisely the first witness's second feature by one row. Adjacent
	// confirmations may tie at the new delivery coordinate but cannot be reordered.
	delayed := append([]divergence.Point(nil), full.feature...)
	found := false
	for i := range delayed {
		if delayed[i].Pivot.Index == e.Second.Feature.Pivot.Index {
			delayed[i].AvailableAt++
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("feature for delay not found")
	}
	late, err := divergence.Match(ctx, full.price, delayed, o)
	if err != nil {
		return err
	}
	if err = verifyExactPairs(full.price, delayed, o, late); err != nil {
		return err
	}
	if late.Unmatched != full.matched.Unmatched+1 {
		return fmt.Errorf("delay must remove exactly one exact-index match")
	}
	for _, event := range late.Events {
		if event.Second.Price.Pivot.Index == e.Second.Price.Pivot.Index {
			return fmt.Errorf("late feature leaked into earlier price decision")
		}
	}
	fmt.Printf("delayed feature: pairs=%d misses=%d witnesses=%d\n", len(late.Pairs), late.Unmatched, len(late.Events))
	fmt.Println("PASS confirmed extrema")
	return nil
}

// main preserves the CLI error boundary and emits no success marker on failure.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// rows=40 finalized=38 first RSI ready=6
// pivots price=31 RSI=31 pairs=31 misses=0 witnesses=5
// cut=7 first pair ready=false pairs=0
// cut=8 first pair ready=true pairs=1
// cut=9 first pair ready=true pairs=2
// first witness kind=2 price rows=8,10 known=11 price move=1.00 RSI move=-2.51
// delayed feature: pairs=30 misses=1 witnesses=3
// PASS confirmed extrema
