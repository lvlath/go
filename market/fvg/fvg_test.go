// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test verifies the public causal geometry, error and ownership laws.
// AI-Hints: compare original endpoint bits and never classify errors by their text.
package fvg_test

import (
	"context"
	"errors"
	"math"
	"sync"
	"testing"

	"github.com/lvlath/go/market/fvg"
)

// TestFVG_BullishAndMomentGolden checks the exact bullish boundaries and third-bar availability.
func TestFVG_BullishAndMomentGolden(t *testing.T) {
	h, l := []float64{10, 13, 14}, []float64{8, 9, 12}
	equal(t, detect(t, h, l, 2), []fvg.Gap{{First: 0, Middle: 1, ConfirmedAt: 2, Lower: 10, Upper: 12, Direction: fvg.Bullish}})
	equal(t, detect(t, h[:2], l[:2], 2), nil)
}

// TestFVG_BearishGolden checks the mirrored bearish geometry at the inclusive threshold.
func TestFVG_BearishGolden(t *testing.T) {
	equal(t, detect(t, []float64{13, 11, 9}, []float64{11, 8, 7}, 2), []fvg.Gap{{First: 0, Middle: 1, ConfirmedAt: 2, Lower: 9, Upper: 11, Direction: fvg.Bearish}})
}

// TestFVG_TouchAndThresholdExclusion excludes touching intervals and a strictly larger threshold.
func TestFVG_TouchAndThresholdExclusion(t *testing.T) {
	equal(t, detect(t, []float64{10, 11, 12}, []float64{8, 9, 10}, 0), nil)
	equal(t, detect(t, []float64{10, 13, 14}, []float64{8, 9, 12}, math.Nextafter(2, math.Inf(1))), nil)
	equal(t, detect(t, []float64{12, 11, 10}, []float64{10, 9, 8}, 0), nil)
}

// TestFVG_WideZoneMaxFloatNoOverflow accepts finite endpoints even when their width overflows binary64.
func TestFVG_WideZoneMaxFloatNoOverflow(t *testing.T) {
	m := math.MaxFloat64
	for _, p := range [][]float64{{-m, 0, m}, {m, 0, -m}, {-10, -5, -2}} {
		equal(t, detect(t, p, p, 0), oracle(p, p, 0))
		equal(t, detect(t, p, p, m), oracle(p, p, m))
	}
}

// TestFVG_ShortHistoryAndValidationErrors requires validation on short inputs and error-atomic ownership.
func TestFVG_ShortHistoryAndValidationErrors(t *testing.T) {
	for n := 0; n < 3; n++ {
		p := make([]float64, n)
		equal(t, detect(t, p, p, 0), nil)
	}
	for _, tc := range invalidHistories(t) {
		t.Run(tc.name, func(t *testing.T) {
			h, l := append([]float64(nil), tc.high...), append([]float64(nil), tc.low...)
			g, e := fvg.Detect(tc.ctx, tc.high, tc.low, fvg.Options{MinimumWidth: tc.width})
			if g != nil || !errors.Is(e, tc.want) {
				t.Fatalf("got %v %v want %v", g, e, tc.want)
			}
			for i, v := range h {
				if math.Float64bits(v) != math.Float64bits(tc.high[i]) {
					t.Fatal("high mutated")
				}
			}
			for i, v := range l {
				if math.Float64bits(v) != math.Float64bits(tc.low[i]) {
					t.Fatal("low mutated")
				}
			}
		})
	}
}

// TestFVG_MultipleOverlappingGaps retains distinct overlapping events in confirmation order.
func TestFVG_MultipleOverlappingGaps(t *testing.T) {
	p := []float64{1, 2, 3, 4}
	equal(t, detect(t, p, p, 0), []fvg.Gap{{First: 0, Middle: 1, ConfirmedAt: 2, Lower: 1, Upper: 3, Direction: fvg.Bullish}, {First: 1, Middle: 2, ConfirmedAt: 3, Lower: 2, Upper: 4, Direction: fvg.Bullish}})
}

// TestFVG_FutureMutationAndChunkingInvariance compares every valid prefix and every fixed chunk size.
func TestFVG_FutureMutationAndChunkingInvariance(t *testing.T) {
	h := []float64{10, 13, 14, 13, 12, 10, 9, 20, 23, 25, 1, 2, 3}
	l := []float64{8, 9, 12, 11, 9, 8, 7, 19, 21, 24, 0, 1, 2}
	all := detect(t, h, l, 1)
	for n := 0; n <= len(h); n++ {
		k := 0
		for k < len(all) && all[k].ConfirmedAt < n {
			k++
		}
		equal(t, detect(t, h[:n], l[:n], 1), all[:k])
	}
	for size := 1; size <= len(h); size++ {
		out := make([]fvg.Gap, 0)
		for s := 0; s < len(h); s += size {
			base, end := max(0, s-2), min(len(h), s+size)
			for _, g := range detect(t, h[base:end], l[base:end], 1) {
				g.First += base
				g.Middle += base
				g.ConfirmedAt += base
				if g.ConfirmedAt >= s {
					out = append(out, g)
				}
			}
		}
		equal(t, out, all)
	}
}

// TestFVG_Cancellation checks cancellation at validation, scan and final-publication polls.
func TestFVG_Cancellation(t *testing.T) {
	p := densePrices(2050)
	for _, poll := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11} {
		ctx, cancel := cancelAtPoll(poll)
		g, e := fvg.Detect(ctx, p, p, fvg.Options{})
		cancel()
		if g != nil || !errors.Is(e, context.Canceled) {
			t.Fatalf("poll %d got %v %v", poll, len(g), e)
		}
	}
}

// TestFVG_ConcurrentOwnership exercises independent calls on shared immutable inputs under race.
func TestFVG_ConcurrentOwnership(t *testing.T) {
	p := []float64{1, 2, 3, 4, 5}
	want := oracle(p, p, 0)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			g, e := fvg.Detect(context.Background(), p, p, fvg.Options{})
			if e != nil || len(g) != len(want) {
				t.Error("unexpected result")
				return
			}
			for j := range g {
				if g[j] != want[j] {
					t.Error("event mismatch")
				}
			}
			g[0].Lower = 999
		}()
	}
	wg.Wait()
	equal(t, detect(t, p, p, 0), want)
	if p[0] != 1 {
		t.Fatal("input mutated")
	}
}

// TestFVG_MiddleBarIndependence proves that valid middle-bar prices cannot act as a hidden impulse filter.
func TestFVG_MiddleBarIndependence(t *testing.T) {
	want := []fvg.Gap{{First: 0, Middle: 1, ConfirmedAt: 2, Lower: 10, Upper: 12, Direction: fvg.Bullish}}
	for _, middle := range [][2]float64{{-100, -90}, {0, 0}, {9, 13}, {100, 200}, {-math.MaxFloat64, math.MaxFloat64}} {
		// The first and third ranges stay unchanged while the entire middle range moves.
		high := []float64{10, middle[1], 14}
		low := []float64{8, middle[0], 12}
		equal(t, detect(t, high, low, 2), want)
	}
}

// TestFVG_ProjectionConcurrentOwnership verifies result and projection independence under concurrent reads.
func TestFVG_ProjectionConcurrentOwnership(t *testing.T) {
	high := []float64{10, 13, 14, 13, 12, 10, 9, 20, 23, 25, 1, 2, 3}
	low := []float64{8, 9, 12, 11, 9, 8, 7, 19, 21, 24, 0, 1, 2}
	opts := fvg.Options{MinimumWidth: 1}
	want := oracle(high, low, opts.MinimumWidth)
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			result, err := fvg.DetectResult(context.Background(), high, low, opts)
			if err != nil || result.IsNil() || len(result.Gaps) != len(want) {
				t.Error("result mismatch", err)
				return
			}
			cloned := result.Clone()
			projected, err := fvg.DetectBearish(context.Background(), high, low, opts)
			if err != nil || len(projected) == 0 {
				t.Error("projection mismatch", err)
				return
			}
			for i, gap := range cloned.Gaps {
				if gap != want[i] {
					t.Error("clone mismatch")
					return
				}
			}
			result.Gaps[0].Lower = -1
			projected[0].Upper = -2
			if cloned.Gaps[0] != want[0] {
				t.Error("independent copy was mutated")
			}
		}()
	}
	wg.Wait()
	equal(t, detect(t, high, low, opts.MinimumWidth), want)
}
