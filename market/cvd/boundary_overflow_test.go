// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File boundary_overflow_test.go guards exact signed and unsigned arithmetic admission.
// These regression cases forbid compensation of unrepresentable intermediate outputs.

package cvd_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/market/cvd"
)

// TestCVD_AsymmetricBoundary2Pow63 distinguishes Buy and Sell at the extra negative endpoint.
func TestCVD_AsymmetricBoundary2Pow63(t *testing.T) {
	const edge = uint64(1) << 63
	r := run(t, []cvd.Trade{trade(cvd.Sell, edge)}, anchors(1))
	if r.Delta[0] != math.MinInt64 || r.Cumulative[0] != math.MinInt64 {
		t.Fatal(r)
	}
	for _, x := range []cvd.Trade{trade(cvd.Buy, edge), trade(cvd.Sell, edge+1), trade(cvd.Buy, math.MaxUint64), trade(cvd.Sell, math.MaxUint64)} {
		fail(context.Background(), t, []cvd.Trade{x}, anchors(1), track, cvd.ErrOverflow)
	}
}

// TestCVD_PrefixOverflowRejection rejects positive and negative overflow before a later compensating record.
func TestCVD_PrefixOverflowRejection(t *testing.T) {
	for _, ts := range [][]cvd.Trade{{trade(cvd.Buy, math.MaxInt64), trade(cvd.Buy, 1), trade(cvd.Sell, 1)}, {trade(cvd.Sell, 1<<63), trade(cvd.Sell, 1), trade(cvd.Buy, 1)}, {trade(cvd.Sell, 1), trade(cvd.Sell, 1<<63)}} {
		fail(context.Background(), t, ts, anchors(len(ts)), track, cvd.ErrOverflow)
	}
	r := run(t, []cvd.Trade{trade(cvd.Buy, math.MaxInt64), trade(cvd.Sell, 1<<63), trade(cvd.Buy, 1)}, anchors(3))
	if r.Cumulative[2] != 0 {
		t.Fatal(r)
	}
}

// TestCVD_UnknownVolumeOverflow checks unsigned headroom and reset-before-record independence.
func TestCVD_UnknownVolumeOverflow(t *testing.T) {
	ts := []cvd.Trade{trade(cvd.Unknown, math.MaxUint64), trade(cvd.Unknown, 1)}
	fail(context.Background(), t, ts, anchors(2), track, cvd.ErrOverflow)
	r := run(t, ts, []bool{true, true})
	if r.UnknownVolume[0] != math.MaxUint64 || r.UnknownVolume[1] != 1 {
		t.Fatal(r)
	}
}

// TestCVD_ExactEndpointTransitions checks all ordinary signs and the extra negative endpoint.
// Each reset starts a new segment; valid boundary cancellation is distinct from hidden overflow.
func TestCVD_ExactEndpointTransitions(t *testing.T) {
	const edge = uint64(1) << 63
	ts := []cvd.Trade{
		trade(cvd.Buy, math.MaxInt64), trade(cvd.Sell, edge), trade(cvd.Buy, 1),
		trade(cvd.Sell, math.MaxInt64), trade(cvd.Sell, 1), trade(cvd.Buy, math.MaxInt64),
		trade(cvd.Buy, 1), trade(cvd.Buy, 0), trade(cvd.Sell, 0),
		trade(cvd.Buy, 1), trade(cvd.Buy, math.MaxInt64-1), trade(cvd.Sell, 0),
	}
	reset := []bool{true, false, false, true, false, false, false, false, false, true, false, false}
	wantDelta := []int64{math.MaxInt64, math.MinInt64, 1, -math.MaxInt64, -1, math.MaxInt64, 1, 0, 0, 1, math.MaxInt64 - 1, 0}
	wantPrefix := []int64{math.MaxInt64, -1, 0, -math.MaxInt64, math.MinInt64, -1, 0, 0, 0, 1, math.MaxInt64, math.MaxInt64}
	got, err := cvd.ComputeStrict(context.Background(), ts, reset, cvd.ExchangeAggressor)
	if err != nil {
		t.Fatal(err)
	}
	equalChannel(t, "Delta", got.Delta, wantDelta)
	equalChannel(t, "Cumulative", got.Cumulative, wantPrefix)
	for i := range ts {
		if !got.Valid[i] || !got.Complete[i] || got.UnknownVolume[i] != 0 {
			t.Fatalf("strict masks at %d: %+v", i, got)
		}
	}
	// A representable final sum cannot repair an unrepresentable individual delta.
	fail(context.Background(), t, []cvd.Trade{trade(cvd.Sell, edge), trade(cvd.Buy, edge)}, anchors(2), track, cvd.ErrOverflow)
	fail(context.Background(), t, []cvd.Trade{trade(cvd.Buy, math.MaxInt64), trade(cvd.Sell, edge+1)}, anchors(2), track, cvd.ErrOverflow)
}

// TestCVD_UnknownAndSignedDomains verifies independent endpoint admission and reset behavior.
// Maximum unsigned uncertainty coexists with both signed endpoints without cross-channel overflow.
func TestCVD_UnknownAndSignedDomains(t *testing.T) {
	ts := []cvd.Trade{trade(cvd.Buy, math.MaxInt64), trade(cvd.Unknown, math.MaxUint64-1), trade(cvd.Unknown, 1), trade(cvd.Unknown, 0), trade(cvd.Sell, 1<<63), trade(cvd.Sell, 1<<63), trade(cvd.Unknown, 0), trade(cvd.Buy, math.MaxInt64)}
	reset := []bool{true, false, false, false, false, true, false, false}
	r := run(t, ts, reset)
	equalChannel(t, "Cumulative", r.Cumulative, []int64{math.MaxInt64, math.MaxInt64, math.MaxInt64, math.MaxInt64, -1, math.MinInt64, math.MinInt64, -1})
	equalChannel(t, "UnknownVolume", r.UnknownVolume, []uint64{0, math.MaxUint64 - 1, math.MaxUint64, math.MaxUint64, math.MaxUint64, 0, 0, 0})
	equalChannel(t, "Complete", r.Complete, []bool{true, false, false, false, false, true, true, true})
	for i, valid := range r.Valid {
		if !valid {
			t.Fatalf("Valid[%d]=false", i)
		}
	}
	// A reset on the third record cannot erase an overflow already required at index one.
	fail(context.Background(), t, []cvd.Trade{trade(cvd.Unknown, math.MaxUint64), trade(cvd.Unknown, 1), trade(cvd.Buy, 1)}, []bool{true, false, true}, track, cvd.ErrOverflow)
}

// TestCVD_MagnitudeWordBoundaries verifies exact signed reconstruction across all bit positions.
// Isolated reset segments distinguish a per-record conversion defect from cumulative overflow.
// Both positive and negative results must preserve every bit of an admitted magnitude.
func TestCVD_MagnitudeWordBoundaries(t *testing.T) {
	const (
		positiveBits = 63 // The positive int64 domain contains bits 0 through 62.
		wordBoundary = 1 << 32
	)
	// Exercise both limbs, including low-word carry and disjoint bit patterns.
	magnitudes := []int64{0, wordBoundary - 1, wordBoundary, wordBoundary + 1,
		0x0123456789abcdef, 0x5555555555555555, 0x2aaaaaaaaaaaaaaa, math.MaxInt64 - 1, math.MaxInt64}
	for bit := 0; bit < positiveBits; bit++ {
		value := int64(1) << bit // Construct the expected value directly in the signed domain.
		magnitudes = append(magnitudes, value-1, value, value+1)
	}
	trades := make([]cvd.Trade, 0, 2*len(magnitudes))
	reset := make([]bool, 0, cap(trades))
	want := make([]int64, 0, cap(trades))
	for _, magnitude := range magnitudes {
		// A fresh segment for each record isolates every possible sign and carry.
		volume := uint64(magnitude) // The independently constructed magnitude is nonnegative.
		trades = append(trades, trade(cvd.Buy, volume), trade(cvd.Sell, volume))
		reset = append(reset, true, true)
		want = append(want, magnitude, -magnitude)
	}
	for _, policy := range []cvd.UnknownPolicy{cvd.RejectUnknown, cvd.TrackUnknown} {
		got, err := cvd.Compute(context.Background(), trades, reset, cvd.Options{Method: cvd.QuoteClassified, UnknownPolicy: policy})
		if err != nil {
			t.Fatal(err)
		}
		equalChannel(t, "Delta", got.Delta, want)
		equalChannel(t, "Cumulative", got.Cumulative, want)
		for i := range trades {
			if !got.Valid[i] || !got.Complete[i] || got.UnknownVolume[i] != 0 {
				t.Fatalf("record %d: invalid or incomplete known contribution", i)
			}
		}
	}
}
