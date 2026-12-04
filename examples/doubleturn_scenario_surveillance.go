//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package main demonstrates a restartable completed-close surveillance pipeline.
// Run explicitly with: go run examples/doubleturn_scenario_surveillance.go
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/doubleturn"
	"github.com/lvlath/go/pivots"
)

// run builds two engineered daily regimes separated by an unavailable quote.
// It compares batch and checkpoint-resumed event ledgers against independently
// specified decision indices and strict neckline inequalities before publication.
// The data is synthetic in USD/share; no historical or predictive claim is made.
func run() error {
	// A completed-session top followed by a missing quote and a mirrored bottom.
	first := []float64{93, 94, 95, 97, 99, 102, 105, 103, 100, 98, 96, 94, 92, 93, 95, 98, 100, 102, 104, 102, 100, 98, 96, 94, 92, 91, 90}
	const mirrorAnchor = 200.0
	const checkpointAt = 25 // Prefix includes the neckline touch, not the later breakout.
	closes := make([]float64, 0, 2*len(first)+1)
	closes = append(closes, first...)
	closes = append(closes, math.NaN())
	for _, price := range first {
		closes = append(closes, mirrorAnchor-price)
	}
	valid := make([]bool, len(closes))
	for i := range valid {
		valid[i] = i != len(first)
	}
	opts := doubleturn.Options{Pivots: pivots.Options{Left: 5, Right: 5}, MinSeparation: 8, MaxSeparation: 20, MaxWait: 4, Tolerance: .015, MinDepth: .08}
	ctx := context.Background()
	// Build the canonical batch result and independently specified expected decision coordinates.
	result, err := doubleturn.DetectResult(ctx, closes, valid, opts)
	if err != nil {
		return fmt.Errorf("batch: %w", err)
	}
	expected := []struct {
		kind               doubleturn.Kind
		a, b, c, known, at int64
		neck, price        float64
	}{{doubleturn.Top, 6, 12, 18, 23, 25, 92, 91}, {doubleturn.Bottom, 34, 40, 46, 51, 53, 108, 109}}
	if len(result.Events) != len(expected) {
		return fmt.Errorf("expected %d decisions, got %d", len(expected), len(result.Events))
	}
	for i, e := range result.Events {
		want := expected[i]
		if e.Candidate.Kind != want.kind || e.Candidate.A.Index != want.a || e.Candidate.B.Index != want.b || e.Candidate.C.Index != want.c || e.GeometryKnownAt != want.known || e.BreakAt != want.at || e.Candidate.B.Value != want.neck || e.BreakClose != want.price {
			return fmt.Errorf("decision %d differs from expected geometry: %+v", i, e)
		}
		// Independently check actual closes, adjacent availability and the strict crossing direction.
		j := e.BreakAt
		neck := e.Candidate.B.Value
		age := j - e.Candidate.C.KnownAt
		if age < 1 || age > opts.MaxWait || !valid[j-1] || !valid[j] || e.BreakClose != closes[j] {
			return fmt.Errorf("decision %d violates time or price availability", i)
		}
		top := e.Candidate.Kind == doubleturn.Top && closes[j-1] >= neck && closes[j] < neck
		bottom := e.Candidate.Kind == doubleturn.Bottom && closes[j-1] <= neck && closes[j] > neck
		if !top && !bottom {
			return fmt.Errorf("decision %d is not a strict crossing", i)
		}
	}
	// Capture the last valid close at a durability boundary, then restart with identical policy.
	live, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	for i := 0; i < checkpointAt; i++ {
		_, ok, err := live.Push(closes[i], valid[i])
		if err != nil {
			return err
		}
		if ok {
			return fmt.Errorf("premature event at %d", i)
		}
	}
	raw, err := json.Marshal(live.Snapshot())
	if err != nil {
		return err
	}
	var state doubleturn.State
	if err = json.Unmarshal(raw, &state); err != nil {
		return err
	}
	if state.PivotState.Next != checkpointAt || state.Active == nil || state.PrevClose != state.Active.B.Value {
		return fmt.Errorf("checkpoint did not preserve the awaiting candidate at a touch")
	}
	resumed, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	if err = resumed.Restore(state); err != nil {
		return err
	}
	// Compare every resumed publication to the independent batch event without re-emitting history.
	published := 0
	for j := checkpointAt; j < len(closes); j++ {
		e, ok, err := resumed.Push(closes[j], valid[j])
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		if published >= len(result.Events) || e != result.Events[published] {
			return fmt.Errorf("restart divergence at bar %d", j)
		}
		fmt.Printf("review kind=%d first=%d neck=%.2f geometry=%d decision=%d close=%.2f\n", e.Candidate.Kind, e.Candidate.A.Index, e.Candidate.B.Value, e.GeometryKnownAt, e.BreakAt, e.BreakClose)
		published++
	}
	if published != len(result.Events) || resumed.Snapshot().PivotState.Next != int64(len(closes)) {
		return fmt.Errorf("incomplete replay")
	}
	// Publication offsets and input identity belong to the service's durable envelope, not State.
	fmt.Printf("PASS doubleturn surveillance: bars=%d gap=%d checkpoint=%d events=%d\n", len(closes), len(first), checkpointAt, published)
	return nil
}

// main publishes an explicit success marker only after all independent checks pass.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// review kind=1 first=6 neck=92.00 geometry=23 decision=25 close=91.00
// review kind=2 first=34 neck=108.00 geometry=51 decision=53 close=109.00
// PASS doubleturn surveillance: bars=55 gap=27 checkpoint=25 events=2
