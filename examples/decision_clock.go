//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Decision-clock audit: asof -> series -> readiness ACF; label maturity is
// checked in the caller, not by the future walk-forward package. All prices,
// clock offsets and publication delays below are engineered, not market data.
// Run from the module root: go run ./examples/decision_clock.go
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/timeseries/acf"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/series"
)

const (
	secondNS     int64 = 1_000_000_000
	count              = 12
	instruments        = 3
	maxAgeNS           = secondNS
	labelDelayNS       = secondNS
	tolerance          = 1e-12 // Small, bounded synthetic binary64 arithmetic only.
)

type feed struct {
	observations []asof.Observation
	prices       []float64 // Payloads are aligned with ORIGINAL delivery indices.
}

type alignedFeed struct {
	source feed
	result *asof.JoinResult
	prices []float64 // Query-grid coordinates; blocked cells are never consumed.
}

type featureGrid struct {
	ready         []bool  // Joint evidence readiness on the full scheduled grid.
	available     []int64 // Latest source availability; meaningful only if ready.
	returns       [instruments][]float64
	featuresReady []bool  // Joint return readiness; first cell of each run is false.
	featuresAt    []int64 // Actual logical publication time; false => zero.
}

func observation(event, available int64, revision uint64, valid bool) asof.Observation {
	return asof.Observation{EventNS: event * secondNS, AvailableNS: available * secondNS, Revision: revision, Valid: valid}
}

// fixture preserves the original delivery order, including late and invalid
// evidence. Feed C starts late, becomes stale, then receives a bad revision.
func fixture() ([instruments]feed, []asof.Query) {
	var feeds [instruments]feed
	queries := make([]asof.Query, count)
	for j := range feeds[:2] {
		feeds[j].observations = make([]asof.Observation, count)
		feeds[j].prices = make([]float64, count)
	}
	for i := range queries {
		t := int64(i)
		queries[i].DecisionNS = t * secondNS
		feeds[0].observations[i] = observation(t, t, 0, true)
		feeds[1].observations[i] = observation(t, t, 0, true)
		feeds[0].prices[i] = 100 + 2*float64(i)
		feeds[1].prices[i] = 200 + 3*float64(i)
	}
	feeds[2] = feed{
		observations: []asof.Observation{
			observation(0, 2, 0, true), observation(1, 2, 0, true),
			observation(3, 3, 0, true), observation(2, 4, 0, true),
			observation(4, 6, 0, true), observation(5, 6, 0, true),
			observation(7, 7, 0, true), observation(7, 7, 1, false),
			observation(8, 8, 0, true), observation(9, 9, 0, true),
			observation(10, 10, 0, true), observation(11, 11, 0, true),
		},
		prices: []float64{300, 304, 312, 308, 316, 320, 328, 0, 332, 336, 340, 344},
	}
	return feeds, queries
}

// alignFeed borrows the original arrays and retains every scheduled query.
// Non-Ready witnesses are preserved for diagnostics but cannot supply prices.
func alignFeed(ctx context.Context, src feed, queries []asof.Query) (alignedFeed, error) {
	if len(src.prices) != len(src.observations) {
		return alignedFeed{}, fmt.Errorf("source payload shape mismatch")
	}
	opts := asof.Options{MaxAgeNS: maxAgeNS, MaxObservations: len(src.observations), MaxQueries: len(queries)}
	result, err := asof.Join(ctx, src.observations, queries, opts)
	if err != nil {
		return alignedFeed{}, err
	}
	if len(result.Matches) != len(queries) || result.Consumed != len(src.observations) {
		return alignedFeed{}, fmt.Errorf("unexpected match or consumed count")
	}
	out := alignedFeed{source: src, result: result, prices: make([]float64, len(queries))}
	for i, q := range queries {
		m, ok := result.At(i)
		if !ok {
			return alignedFeed{}, fmt.Errorf("missing query coordinate %d", i)
		}
		if m.Status == asof.Missing {
			if m.Index != -1 || m.AgeNS != 0 {
				return alignedFeed{}, fmt.Errorf("missing witness %d malformed", i)
			}
			continue
		}
		// Verify causality and age against the actual source, even on blocked rows.
		if m.Index < 0 || m.Index >= len(src.observations) {
			return alignedFeed{}, fmt.Errorf("bad witness at %d", i)
		}
		row := src.observations[m.Index]
		if row.AvailableNS > q.DecisionNS || m.AgeNS != q.DecisionNS-row.EventNS {
			return alignedFeed{}, fmt.Errorf("noncausal witness at %d", i)
		}
		if m.Status == asof.Ready {
			if !row.Valid || m.AgeNS > maxAgeNS || src.prices[m.Index] <= 0 {
				return alignedFeed{}, fmt.Errorf("inadmissible price at %d", i)
			}
			out.prices[i] = src.prices[m.Index]
		}
	}
	return out, nil
}

// buildFeatures invokes series only on contiguous, jointly admitted runs. It
// preserves the index of each return and performs an independent pairwise check.
func buildFeatures(feeds [instruments]alignedFeed, queries []asof.Query) (featureGrid, error) {
	n := len(queries)
	grid := featureGrid{ready: make([]bool, n), available: make([]int64, n), featuresReady: make([]bool, n), featuresAt: make([]int64, n)}
	times := make([]int64, n)
	for j := range grid.returns {
		grid.returns[j] = make([]float64, n)
	}
	for i, q := range queries {
		times[i] = q.DecisionNS
		grid.ready[i] = true
		for _, f := range feeds {
			m := f.result.Matches[i]
			if m.Status != asof.Ready {
				grid.ready[i] = false
				break
			}
			grid.available[i] = max(grid.available[i], f.source.observations[m.Index].AvailableNS)
		}
		if !grid.ready[i] {
			grid.available[i] = 0
		}
	}
	// Validate the schedule as an actual fixed grid. The numeric input is its
	// binary coverage indicator, not a gap-filled price series.
	indicator := make([]float64, n)
	for i, ready := range grid.ready {
		if ready {
			indicator[i] = 1
		}
	}
	if _, err := series.Validate(times, indicator, series.GridOptions{CadenceNS: secondNS}); err != nil {
		return featureGrid{}, err
	}
	for start := 0; start < n; {
		if !grid.ready[start] {
			start++
			continue
		}
		end := start + 1
		for end < n && grid.ready[end] {
			end++
		}
		for j, f := range feeds {
			if _, err := series.Validate(times[start:end], f.prices[start:end], series.GridOptions{CadenceNS: secondNS}); err != nil {
				return featureGrid{}, err
			}
			r, err := series.SimpleReturns(f.prices[start:end])
			if err != nil {
				return featureGrid{}, err
			}
			if len(r.Values) != end-start || len(r.Valid) != end-start {
				return featureGrid{}, fmt.Errorf("return shape mismatch")
			}
			for k, valid := range r.Valid {
				if valid != (k > 0) {
					return featureGrid{}, fmt.Errorf("wrong return mask at %d", start+k)
				}
				if valid {
					grid.returns[j][start+k] = r.Values[k]
				}
			}
		}
		for i := start + 1; i < end; i++ {
			grid.featuresReady[i] = true
			// The scenario explicitly models synchronous completion at the
			// decision tick, after reading both endpoint witnesses. A real
			// adapter must measure transformation completion independently.
			grid.featuresAt[i] = queries[i].DecisionNS
		}
		start = end
	}
	for i, q := range queries {
		want := i > 0 && grid.ready[i-1] && grid.ready[i]
		if grid.featuresReady[i] != want {
			return featureGrid{}, fmt.Errorf("return bridges a gap at %d", i)
		}
		if !want {
			if grid.featuresAt[i] != 0 {
				return featureGrid{}, fmt.Errorf("unavailable feature published at %d", i)
			}
			continue
		}
		if grid.featuresAt[i] != q.DecisionNS || grid.available[i] > grid.featuresAt[i] || grid.available[i-1] > grid.featuresAt[i] {
			return featureGrid{}, fmt.Errorf("feature availability at %d", i)
		}
		for j, f := range feeds {
			expected := f.prices[i]/f.prices[i-1] - 1
			if math.Abs(grid.returns[j][i]-expected) > tolerance {
				return featureGrid{}, fmt.Errorf("return witness mismatch instrument %d row %d", j, i)
			}
		}
	}
	return grid, nil
}

// coverageAudit measures clustering of availability on the original grid.
// This descriptive ACF is never used as a decision feature, and blocked rows
// contribute binary zeros, not fabricated price observations.
func coverageAudit(ready []bool) (int, float64, error) {
	indicator := make([]float64, len(ready))
	countReady := 0
	for i, valid := range ready {
		if valid {
			indicator[i] = 1
			countReady++
		}
	}
	r, err := acf.ComputeDefault(indicator, 1)
	if err != nil {
		return 0, 0, err
	}
	mean := float64(countReady) / float64(len(ready))
	numerator, denominator := 0.0, 0.0
	for i, x := range indicator {
		d := x - mean
		denominator += d * d
		if i > 0 {
			numerator += d * (indicator[i-1] - mean)
		}
	}
	expected := numerator / denominator
	if len(r.Values) != 2 || len(r.PairCounts) != 2 || r.Values[0] != 1 || r.PairCounts[0] != len(ready) || r.PairCounts[1] != len(ready)-1 || math.Abs(r.Mean-mean) > tolerance || math.Abs(r.Values[1]-expected) > tolerance {
		return 0, 0, fmt.Errorf("availability ACF witness mismatch")
	}
	return countReady, r.Values[1], nil
}

// maturedLabel preserves the issue index, outcome value, exclusive horizon end
// and actual label-publication time. A label is read only after admission.
type maturedLabel struct {
	index      int
	value      float64
	horizonEnd int64
	labelAt    int64
}

type maturityAudit struct {
	admitted  []maturedLabel
	immature  []int
	gap       []int
	noHorizon []int
}

// matureLabels is a caller-side demonstration of ONE admission predicate, not
// an implementation of walk-forward splitting, embargo, purge, fitting or
// scoring. The engineered target is a one-step forward return of feed A.
// Label publication is one tick after the terminal decision, and both endpoint
// inputs must be ready. The frozen cutoff is a logical boundary after that tick.
func matureLabels(grid featureGrid, queries []asof.Query, cutoff int64) (maturityAudit, error) {
	audit := maturityAudit{}
	for i, ready := range grid.featuresReady {
		if !ready || grid.featuresAt[i] > cutoff {
			continue
		}
		end := i + 1
		if end >= len(queries) {
			audit.noHorizon = append(audit.noHorizon, i)
			continue
		}
		if !grid.ready[end] {
			audit.gap = append(audit.gap, i)
			continue
		}
		// Keep the exclusive horizon and actual label availability separate.
		// The two engineered offsets happen to be equal in this scenario.
		terminal := queries[end].DecisionNS
		if terminal > math.MaxInt64-max(secondNS, labelDelayNS) {
			return maturityAudit{}, fmt.Errorf("label clock overflow")
		}
		horizonEnd := terminal + secondNS
		labelAt := terminal + labelDelayNS
		if labelAt > cutoff || horizonEnd > cutoff {
			audit.immature = append(audit.immature, i)
			continue
		}
		if !grid.featuresReady[end] {
			return maturityAudit{}, fmt.Errorf("missing admitted label return at %d", end)
		}
		// Only after the horizon and availability gates may the adapter read
		// the observed forward return. The feature at i remains frozen.
		audit.admitted = append(audit.admitted, maturedLabel{index: i, value: grid.returns[0][end], horizonEnd: horizonEnd, labelAt: labelAt})
	}
	return audit, nil
}

func statusName(s asof.Status) string {
	switch s {
	case asof.Missing:
		return "Missing"
	case asof.Invalid:
		return "Invalid"
	case asof.Stale:
		return "Stale"
	case asof.Ready:
		return "Ready"
	default:
		return "Unclassified"
	}
}

func run() error {
	raw, queries := fixture()
	var aligned [instruments]alignedFeed
	ctx := context.Background()
	for j, f := range raw {
		a, err := alignFeed(ctx, f, queries)
		if err != nil {
			return fmt.Errorf("instrument %d: %w", j, err)
		}
		aligned[j] = a
	}
	grid, err := buildFeatures(aligned, queries)
	if err != nil {
		return err
	}
	// Explicit expected C witnesses are independent of the production join.
	wantC := []asof.Match{
		{Index: -1, Status: asof.Missing}, {Index: -1, Status: asof.Missing},
		{Index: 1, Status: asof.Ready, AgeNS: secondNS}, {Index: 2, Status: asof.Ready},
		{Index: 2, Status: asof.Ready, AgeNS: secondNS}, {Index: 2, Status: asof.Stale, AgeNS: 2 * secondNS},
		{Index: 5, Status: asof.Ready, AgeNS: secondNS}, {Index: 7, Status: asof.Invalid},
		{Index: 8, Status: asof.Ready}, {Index: 9, Status: asof.Ready},
		{Index: 10, Status: asof.Ready}, {Index: 11, Status: asof.Ready},
	}
	wantReturns := []bool{false, false, false, true, true, false, false, false, false, true, true, true}
	if !slices.Equal(aligned[2].result.Matches, wantC) || !slices.Equal(grid.featuresReady, wantReturns) {
		return fmt.Errorf("delayed-feed or contiguous-return invariant failed")
	}
	// Prefix replay proves that a future revision or arrival cannot alter the
	// earlier issue. At t=5 the delayed t=6 batch is not visible.
	const cutRows = 6
	prefix, err := asof.Join(ctx, raw[2].observations[:4], queries[:cutRows], asof.Options{MaxAgeNS: maxAgeNS, MaxObservations: count, MaxQueries: count})
	if err != nil {
		return err
	}
	if prefix.Consumed != 4 || !slices.Equal(prefix.Matches, aligned[2].result.Matches[:cutRows]) {
		return fmt.Errorf("prefix replay differs")
	}
	covered, rho, err := coverageAudit(grid.ready)
	if err != nil {
		return err
	}
	cutoff := queries[len(queries)-1].DecisionNS
	audit, err := matureLabels(grid, queries, cutoff)
	if err != nil {
		return err
	}
	if covered != 8 || len(audit.admitted) != 2 || !slices.Equal(audit.immature, []int{10}) || !slices.Equal(audit.gap, []int{4}) || !slices.Equal(audit.noHorizon, []int{11}) {
		return fmt.Errorf("label-maturity or coverage witness mismatch")
	}
	wantLabels := []maturedLabel{{index: 3, value: 108.0/106.0 - 1, horizonEnd: 5 * secondNS, labelAt: 5 * secondNS}, {index: 9, value: 120.0/118.0 - 1, horizonEnd: 11 * secondNS, labelAt: 11 * secondNS}}
	for i, want := range wantLabels {
		got := audit.admitted[i]
		if got.index != want.index || got.horizonEnd != want.horizonEnd || got.labelAt != want.labelAt || math.Abs(got.value-want.value) > tolerance {
			return fmt.Errorf("matured label %d differs", i)
		}
	}

	fmt.Println("Decision clock: synthetic three-instrument audit (1s grid, max age 1s)")
	for i, q := range queries {
		c := aligned[2].result.Matches[i]
		fmt.Printf("t=%2ds indices=%2d/%2d/%2d C=%-7s age=%ds joint=%t return=%t", q.DecisionNS/secondNS, aligned[0].result.Matches[i].Index, aligned[1].result.Matches[i].Index, c.Index, statusName(c.Status), c.AgeNS/secondNS, grid.ready[i], grid.featuresReady[i])
		if grid.featuresReady[i] {
			fmt.Printf(" returns=%.4f/%.4f/%.4f published=%ds", grid.returns[0][i], grid.returns[1][i], grid.returns[2][i], grid.featuresAt[i]/secondNS)
		}
		fmt.Println()
	}
	fmt.Printf("coverage=%d/%d readiness-acf(1)=%.4f pairs=%d\n", covered, len(queries), rho, len(queries)-1)
	fmt.Printf("frozen prefix rows=%d consumed=%d unchanged=true\n", cutRows, prefix.Consumed)
	fmt.Printf("label cutoff=%ds admitted=%d immature=%v gap=%v no-horizon=%v\n", cutoff/secondNS, len(audit.admitted), audit.immature, audit.gap, audit.noHorizon)
	for _, label := range audit.admitted {
		fmt.Printf("label row=%d value=%.4f horizon-end=%ds available=%ds\n", label.index, label.value, label.horizonEnd/secondNS, label.labelAt/secondNS)
	}
	fmt.Println("walkforward: not linked; caller-side maturity predicate only")
	fmt.Println("PASS decision_clock")
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// Decision clock: synthetic three-instrument audit (1s grid, max age 1s)
// t= 0s indices= 0/ 0/-1 C=Missing age=0s joint=false return=false
// t= 1s indices= 1/ 1/-1 C=Missing age=0s joint=false return=false
// t= 2s indices= 2/ 2/ 1 C=Ready   age=1s joint=true return=false
// t= 3s indices= 3/ 3/ 2 C=Ready   age=0s joint=true return=true returns=0.0192/0.0146/0.0263 published=3s
// t= 4s indices= 4/ 4/ 2 C=Ready   age=1s joint=true return=true returns=0.0189/0.0144/0.0000 published=4s
// t= 5s indices= 5/ 5/ 2 C=Stale   age=2s joint=false return=false
// t= 6s indices= 6/ 6/ 5 C=Ready   age=1s joint=true return=false
// t= 7s indices= 7/ 7/ 7 C=Invalid age=0s joint=false return=false
// t= 8s indices= 8/ 8/ 8 C=Ready   age=0s joint=true return=false
// t= 9s indices= 9/ 9/ 9 C=Ready   age=0s joint=true return=true returns=0.0172/0.0134/0.0120 published=9s
// t=10s indices=10/10/10 C=Ready   age=0s joint=true return=true returns=0.0169/0.0132/0.0119 published=10s
// t=11s indices=11/11/11 C=Ready   age=0s joint=true return=true returns=0.0167/0.0130/0.0118 published=11s
// coverage=8/12 readiness-acf(1)=-0.0417 pairs=11
// frozen prefix rows=6 consumed=4 unchanged=true
// label cutoff=11s admitted=2 immature=[10] gap=[4] no-horizon=[11]
// label row=3 value=0.0189 horizon-end=5s available=5s
// label row=9 value=0.0169 horizon-end=11s available=11s
// walkforward: not linked; caller-side maturity predicate only
// PASS decision_clock
