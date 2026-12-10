//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Industrial telemetry: rank an independently generated sensor waveform against
// historical windows. Validate exact cadence, compress fractional segments, check
// SAX's Euclidean lower bound, and align exact DTW. TFSAX remains an explicitly
// research-only comparison; recall is measured, not a pruning guarantee.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/dtw"
	"github.com/lvlath/go/timeseries/paa"
	"github.com/lvlath/go/timeseries/sax"
	"github.com/lvlath/go/timeseries/series"
	"github.com/lvlath/go/timeseries/tfsax"
)

func run() error {
	ctx := context.Background()
	corpus, err := tfsax.GenerateFamily(tfsax.FamilyWarp, 91, 20, 32)
	if err != nil {
		return err
	}
	independent, err := tfsax.GenerateFamily(tfsax.FamilyWarp, 1091, 1, 32)
	if err != nil {
		return err
	}
	q := independent[0].Values
	times := make([]int64, len(q))
	for i := range times {
		times[i] = int64(i) * 10_000_000
	}
	if _, err := series.Validate(times, q, series.GridOptions{CadenceNS: 10_000_000}); err != nil {
		return err
	}
	p, err := paa.Transform(q, 8)
	if err != nil {
		return err
	}
	s, err := stats.SummarizePopulation(q)
	if err != nil {
		return err
	}
	var avg float64
	for _, x := range p.Values {
		avg += x / 8
	}
	if math.Abs(avg-s.Mean) > 1e-12*math.Max(1, math.Abs(s.Mean)) {
		return fmt.Errorf("PAA mean conservation")
	}
	// Explicit raw thresholds chosen for the independent fixture; MINDIST is Euclidean only.
	encoder, err := sax.NewEncoder(sax.Options{Segments: 8, Alphabet: 4, Normalization: sax.Raw, Breakpoints: []float64{-1, 0, 1}, BreakpointID: "telemetry-demo-v1"})
	if err != nil {
		return err
	}
	a, err := encoder.Encode(q)
	if err != nil {
		return err
	}
	b, err := encoder.Encode(corpus[0].Values)
	if err != nil {
		return err
	}
	bound, err := encoder.Mindist(a, b)
	if err != nil {
		return err
	}
	var euclidean float64
	for i, x := range q {
		euclidean = math.Hypot(euclidean, x-corpus[0].Values[i])
	}
	if bound > euclidean+1e-10 {
		return fmt.Errorf("Euclidean lower bound violated")
	}
	aligned, err := dtw.Align(q, q, dtw.WithWindow(4))
	if err != nil {
		return err
	}
	if !aligned.Reachable || aligned.Distance != 0 {
		return fmt.Errorf("self alignment not zero")
	}
	query := tfsax.Query{Values: q, TopK: 3}
	exact, err := tfsax.ScanExact(ctx, corpus, query, 4)
	if err != nil {
		return err
	}
	shortlist, err := tfsax.ScanSAXWithOptions(ctx, corpus, query, tfsax.SAXSearchOptions{Window: 4, Shortlist: 10, Segments: 8, Alphabet: 8})
	if err != nil {
		return err
	}
	recall := tfsax.RecallAtK(shortlist.Candidates, exact.Candidates)
	if !exact.Complete || !shortlist.Complete || !exact.Diagnostics.Exact || shortlist.Diagnostics.Exact || !recall.Applicable || len(exact.Candidates) != 3 {
		return fmt.Errorf("invalid research evidence")
	}
	fmt.Printf("historical windows=%d samples=%d PAA segments=%d exact top-K=%d\n", len(corpus), len(q), len(p.Values), len(exact.Candidates))
	fmt.Printf("query PAA=%v SAX=%v\n", p.Values, a.Symbols)
	fmt.Printf("first corpus ID=%v MINDIST=%.6f Euclidean=%.6f\n", corpus[0].ID, bound, euclidean)
	fmt.Printf("exact IDs=%v shortlist IDs=%v\n", exact.Candidates, shortlist.Candidates)
	fmt.Printf("strict-ID recall=%+v\n", recall)
	for _, id := range exact.Candidates {
		for _, candidate := range corpus {
			if candidate.ID != id {
				continue
			}
			distance, err := dtw.Align(q, candidate.Values, dtw.WithWindow(4))
			if err != nil {
				return err
			}
			if !distance.Reachable {
				return fmt.Errorf("exact ID %v has no DTW path", id)
			}
			fmt.Printf("exact candidate=%v DTW=%.6f\n", id, distance.Distance)
			break
		}
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// historical windows=20 samples=32 PAA segments=8 exact top-K=3
}
