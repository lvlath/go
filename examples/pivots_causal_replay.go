//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/pivots_causal_replay.go
// Scenario: reconcile a historical swing ledger against a restarted live feed.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"time"

	"github.com/lvlath/go/pivots"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() error {
	// Engineered USD close prices, five-minute UTC grid; not historical observations.
	prices := []float64{100, 101, 104, 103, 102, 99, 98, 100, 103, 105, 104, 102, math.NaN(), 101, 100, 97, 99, 101, 104, 102, 100, 99, 101, 103}
	mask := make([]bool, len(prices))
	for i := range mask {
		mask[i] = i != 12
	}
	opts := pivots.Options{Left: 2, Right: 2}
	batch, err := pivots.DetectResult(context.Background(), prices, mask, opts)
	if err != nil {
		return err
	}
	s, err := pivots.New(opts)
	if err != nil {
		return err
	}
	start := time.Date(2026, 1, 5, 9, 5, 0, 0, time.UTC)
	seen := 0
	for j, price := range prices {
		if j == 10 {
			// JSON round-trip demonstrates caller-owned v1 wire envelope payload.
			wire, err := json.Marshal(s.Snapshot())
			if err != nil {
				return err
			}
			var state pivots.State
			if err := json.Unmarshal(wire, &state); err != nil {
				return err
			}
			s, err = pivots.New(opts)
			if err != nil {
				return err
			}
			if err := s.Restore(state); err != nil {
				return err
			}
			fmt.Printf("restart next=%d tail=%d\n", state.Next, len(state.Tail))
		}
		e, ok, err := s.Push(price, mask[j])
		if err != nil {
			return err
		}
		want, expected := windowWitness(prices, mask, j, opts)
		if ok != expected || (ok && e != want) {
			return fmt.Errorf("independent window mismatch at %d: got %v want %v", j, e, want)
		}
		if !ok {
			continue
		}
		if e.KnownAt != int64(j) || seen >= len(batch.Events) || e != batch.Events[seen] {
			return fmt.Errorf("causal ledger mismatch at %d", j)
		}
		origin := start.Add(time.Duration(e.Index) * 5 * time.Minute)
		available := start.Add(time.Duration(e.KnownAt) * 5 * time.Minute)
		fmt.Printf("kind=%d index=%d known=%d close=%s available=%s value=%.0f\n", e.Kind, e.Index, e.KnownAt, origin.Format("15:04"), available.Format("15:04"), e.Value)
		seen++
	}
	if seen != len(batch.Events) || s.Snapshot().Next != int64(len(prices)) {
		return fmt.Errorf("incomplete replay: %d of %d events", seen, len(batch.Events))
	}
	fmt.Printf("PASS pivots: observations=%d events=%d\n", len(prices), seen)
	return nil
}

// windowWitness is a direct independent window check, not a deque copy.
func windowWitness(x []float64, valid []bool, j int, opts pivots.Options) (pivots.Event, bool) {
	i := j - opts.Right
	if i < opts.Left {
		return pivots.Event{}, false
	}
	hi, lo := true, true
	for k := i - opts.Left; k <= j; k++ {
		if !valid[k] {
			return pivots.Event{}, false
		}
		if k != i {
			hi = hi && x[i] > x[k]
			lo = lo && x[i] < x[k]
		}
	}
	var kind pivots.Kind
	if hi {
		kind = pivots.Peak
	} else if lo {
		kind = pivots.Trough
	} else {
		return pivots.Event{}, false
	}
	return pivots.Event{Kind: kind, Index: int64(i), KnownAt: int64(j), Value: x[i]}, true
}

// Output:
// kind=1 index=2 known=4 close=09:15 available=09:25 value=104
// kind=2 index=6 known=8 close=09:35 available=09:45 value=98
// restart next=10 tail=4
// kind=1 index=9 known=11 close=09:50 available=10:00 value=105
// kind=2 index=15 known=17 close=10:20 available=10:30 value=97
// kind=1 index=18 known=20 close=10:35 available=10:45 value=104
// kind=2 index=21 known=23 close=10:50 available=11:00 value=99
// PASS pivots: observations=24 events=6
