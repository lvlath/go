// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test verifies the public facade and signed-coordinate queries.
// These tests compare complete canonical results and independent integer endpoints.
package volumeprofile_test

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/market/volumeprofile"
)

// TestVolumeProfile_PublicConstants anchors the stable policy and machine-readable metadata.
// Literal expectations deliberately remain independent of production constants.
func TestVolumeProfile_PublicConstants(t *testing.T) {
	mustEqualInt(t, volumeprofile.MaxBins, 65536, "bin limit")
	mustEqualInt(t, volumeprofile.StandardValueAreaBPS, 7000, "70-percent preset")
	mustEqualInt(t, volumeprofile.FullVolumeBPS, 10000, "full-volume preset")
	mustEqualString(t, volumeprofile.MethodTradeBinsV1, "trade-bins-v1", "method ID")
	mustEqualString(t, volumeprofile.ReasonNoVolume, "no_volume", "undefined reason")
}

// TestVolumeProfile_PresetParity verifies that both convenience calls are exact projections of Compute.
// Positive, empty, maximum-volume and wide-grid results must agree in every field and own their slices.
func TestVolumeProfile_PresetParity(t *testing.T) {
	ctx := context.Background()
	for _, preset := range profilePresets() {
		t.Run(preset.name, func(t *testing.T) {
			for _, tc := range []struct {
				name   string
				opts   volumeprofile.Options
				trades []volumeprofile.Trade
			}{
				{"golden", optsFor(4, 1), makeTrades(0, 1, 1, 4, 3, 2)},
				{"zero_ties", optsFor(5, 1), makeTrades(0, 1, 0, 0, 5, 0, 4)},
				{"no_volume", optsFor(3, 1), nil},
				{"zero_lots", optsFor(3, 1), makeTrades(0, 1, 0, 0, 0)},
				{"max_total", optsFor(2, 1), makeTrades(0, 1, math.MaxUint64-1, 1)},
				{
					"wide_grid",
					volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 3},
					[]volumeprofile.Trade{{PriceTick: math.MinInt64, VolumeLots: 2}, {PriceTick: 0, VolumeLots: 3}},
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					// Select the preset independently in the reference call, not from its result.
					opts := tc.opts
					opts.ValueAreaBPS = preset.bps
					before := slices.Clone(tc.trades)
					want := mustCompute(t, tc.trades, opts)
					got, err := preset.call(ctx, tc.trades, opts.MinTick, opts.TicksPerBin, opts.Bins)
					if err != nil {
						t.Fatal(err)
					}
					mustResult(t, got, want)
					// Use a one-bit mutation even when the first bin equals MaxUint64.
					first := want.BinVolumes[0]
					got.BinVolumes[0] ^= 1
					if want.BinVolumes[0] != first || !slices.Equal(tc.trades, before) {
						t.Fatal("preset aliased the reference output or changed the input")
					}
				})
			}
		})
	}
}

// TestVolumeProfile_PresetErrorPrecedence checks context, grid and data errors through every wrapper.
// A zero-lot range error after an overflowing prefix must never become ErrOverflow.
func TestVolumeProfile_PresetErrorPrecedence(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel() // Deterministically cancel before entering either facade.
	badPrefix := []volumeprofile.Trade{
		{PriceTick: 0, VolumeLots: math.MaxUint64},
		{PriceTick: 0, VolumeLots: 1},
		{PriceTick: 4, VolumeLots: 0},
	}
	for _, preset := range profilePresets() {
		t.Run(preset.name, func(t *testing.T) {
			for _, tc := range []struct {
				name   string
				ctx    context.Context
				opts   volumeprofile.Options
				trades []volumeprofile.Trade
				want   error
			}{
				{"nil_context", nil, volumeprofile.Options{}, badPrefix, volumeprofile.ErrNilContext},
				{"canceled_context", canceled, volumeprofile.Options{}, badPrefix, context.Canceled},
				{"bad_width", ctx, volumeprofile.Options{Bins: 1}, badPrefix, volumeprofile.ErrInvalidOption},
				{"bad_bins", ctx, optsFor(65537, 1), badPrefix, volumeprofile.ErrInvalidOption},
				{"grid_overflow", ctx, volumeprofile.Options{MinTick: math.MaxInt64, TicksPerBin: 1, Bins: 1}, badPrefix, volumeprofile.ErrOverflow},
				{"range_precedes_total", ctx, optsFor(4, 1), badPrefix, volumeprofile.ErrRange},
				{"total_overflow", ctx, optsFor(4, 1), badPrefix[:2], volumeprofile.ErrOverflow},
			} {
				t.Run(tc.name, func(t *testing.T) {
					// Check the actual sentinel and the absence of any partially published result.
					before := slices.Clone(tc.trades)
					got, err := preset.call(tc.ctx, tc.trades, tc.opts.MinTick, tc.opts.TicksPerBin, tc.opts.Bins)
					mustErrorIs(t, err, tc.want)
					mustNilState(t, got, true, "failed preset")
					if !slices.Equal(tc.trades, before) {
						t.Fatal("preset mutated rejected records")
					}
				})
			}
		})
	}
}

// TestVolumeProfile_PresetCancellation verifies that wrappers preserve in-flight cancellation.
// Poll-controlled contexts avoid sleeps, deadlines and scheduler-dependent output.
func TestVolumeProfile_PresetCancellation(t *testing.T) {
	trades := make([]volumeprofile.Trade, 2049)
	for _, preset := range profilePresets() {
		t.Run(preset.name, func(t *testing.T) {
			for _, at := range []int{2, 3, 5, 8} {
				base, cancel := context.WithCancel(context.Background())
				ctx := &pollContext{Context: base, cancel: cancel, at: at}
				// Empty volume still traverses price validation, accumulation and publication.
				got, err := preset.call(ctx, trades, 0, 1, 1)
				cancel()
				mustErrorIs(t, err, context.Canceled)
				mustNilState(t, got, true, "canceled preset")
				mustEqualInt(t, ctx.calls, at, "cancellation observation")
			}
		})
	}
}

// TestOptions_BinBoundsExact verifies signed endpoints and the half-open coordinate contract.
// The wide-grid case deliberately requires a mathematical span wider than int64.
func TestOptions_BinBoundsExact(t *testing.T) {
	for _, tc := range []struct {
		name         string
		opts         volumeprofile.Options
		index        int
		lower, upper int64
	}{
		{"negative", volumeprofile.Options{MinTick: -50, TicksPerBin: 10, Bins: 10, ValueAreaBPS: 1}, 0, -50, -40},
		{"cross_zero", volumeprofile.Options{MinTick: -5, TicksPerBin: 4, Bins: 3, ValueAreaBPS: 7000}, 1, -1, 3},
		{"positive", volumeprofile.Options{MinTick: 22000, TicksPerBin: 2, Bins: 32, ValueAreaBPS: 7000}, 31, 22062, 22064},
		{"min_tick", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1, Bins: 1, ValueAreaBPS: 1}, 0, math.MinInt64, math.MinInt64 + 1},
		{"zero_endpoint", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 2, ValueAreaBPS: 7000}, 1, -(1 << 62), 0},
		{"unsigned_span", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 3, ValueAreaBPS: 7000}, 2, 0, 1 << 62},
		{"max_endpoint", volumeprofile.Options{MinTick: math.MinInt64 + 1, TicksPerBin: math.MaxInt64, Bins: 2, ValueAreaBPS: 10000}, 1, 0, math.MaxInt64},
		// Negative remainders must survive a zero crossing without moving a bin edge.
		{"negative_remainder_cross_zero", volumeprofile.Options{MinTick: math.MinInt64 + 1, TicksPerBin: 1 << 62, Bins: 3, ValueAreaBPS: 7000}, 1, -(1 << 62) + 1, 1},
		{"negative_remainder_positive_lower", volumeprofile.Options{MinTick: math.MinInt64 + 1, TicksPerBin: 1 << 62, Bins: 3, ValueAreaBPS: 7000}, 2, 1, (1 << 62) + 1},
		// The mathematical full span exceeds MaxInt64, but its exclusive endpoint is exactly MaxInt64.
		{"max_endpoint_negative_remainder", volumeprofile.Options{MinTick: -3, TicksPerBin: (1 << 62) + 1, Bins: 2, ValueAreaBPS: 10000}, 1, (1 << 62) - 2, math.MaxInt64},
		{"min_origin_max_width", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: math.MaxInt64, Bins: 2, ValueAreaBPS: 10000}, 1, -1, math.MaxInt64 - 1},
		// Positive residuals and the most negative signed quotient remain exact.
		{"positive_remainder", volumeprofile.Options{MinTick: math.MaxInt64 - 17, TicksPerBin: 5, Bins: 3, ValueAreaBPS: 7000}, 2, math.MaxInt64 - 7, math.MaxInt64 - 2},
		{"min_quotient_last_bin", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1, Bins: 65536, ValueAreaBPS: 1}, 65535, math.MinInt64 + 65535, math.MinInt64 + 65536},
		{"max_bins", volumeprofile.Options{MinTick: -65536, TicksPerBin: 2, Bins: 65536, ValueAreaBPS: 1}, 65535, 65534, 65536},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lower, upper, err := tc.opts.BinBounds(tc.index)
			if err != nil || lower != tc.lower || upper != tc.upper {
				t.Fatalf("bin %d: [%d,%d), err=%v; want [%d,%d)", tc.index, lower, upper, err, tc.lower, tc.upper)
			}
			// Independently confirm both mathematical endpoints before checking profile membership.
			compareBoundsOracle(t, tc.opts, tc.index)
			// Admit the first and last price tick of exactly this interval.
			trades := []volumeprofile.Trade{{PriceTick: lower, VolumeLots: 1}, {PriceTick: upper - 1, VolumeLots: 2}}
			got := mustCompute(t, trades, tc.opts)
			if got.POC != tc.index || got.VAL != tc.index || got.VAH != tc.index || got.TotalVolume != 3 || got.BinVolumes[tc.index] != 3 {
				t.Fatalf("coordinate/profile disagreement: bin=%d result=%+v", tc.index, got)
			}
			// A shared upper edge enters the next bin; the last upper edge is excluded.
			if tc.index+1 < tc.opts.Bins {
				next := mustCompute(t, []volumeprofile.Trade{{PriceTick: upper, VolumeLots: 1}}, tc.opts)
				mustEqualInt(t, next.POC, tc.index+1, "shared upper edge")
			} else {
				mustFailure(context.Background(), t, []volumeprofile.Trade{{PriceTick: upper}}, tc.opts, volumeprofile.ErrRange)
			}
		})
	}
}

// TestOptions_BinBoundsErrors fixes error precedence and zero endpoints for rejected coordinate queries.
// It rejects even a negative undefined index after validating the complete grid policy.
func TestOptions_BinBoundsErrors(t *testing.T) {
	for _, tc := range []struct {
		name  string
		opts  volumeprofile.Options
		index int
		want  error
	}{
		{"width", volumeprofile.Options{}, -1, volumeprofile.ErrInvalidOption},
		{"bins", optsFor(65537, 1), -1, volumeprofile.ErrInvalidOption},
		{"bps", optsFor(1, 0), -1, volumeprofile.ErrInvalidOption},
		{"overflow", volumeprofile.Options{MinTick: math.MaxInt64, TicksPerBin: 1, Bins: 1, ValueAreaBPS: 1}, -1, volumeprofile.ErrOverflow},
		{"high_word", volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 4, ValueAreaBPS: 1}, 0, volumeprofile.ErrOverflow},
		{"negative_index", optsFor(4, 7000), -1, volumeprofile.ErrRange},
		{"one_past_end", optsFor(4, 7000), 4, volumeprofile.ErrRange},
		{"extreme_index", optsFor(4, 7000), math.MaxInt, volumeprofile.ErrRange},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lower, upper, err := tc.opts.BinBounds(tc.index)
			mustErrorIs(t, err, tc.want)
			if lower != 0 || upper != 0 {
				t.Fatalf("rejected bounds leaked endpoints [%d,%d)", lower, upper)
			}
		})
	}
	// A valid no-volume result carries -1, which must not be decoded as a price.
	opts := optsFor(3, 7000)
	noVolume := mustCompute(t, nil, opts)
	_, _, err := opts.BinBounds(noVolume.POC)
	mustErrorIs(t, err, volumeprofile.ErrRange)
}

// TestVolumeProfile_ExhaustiveSmallHistograms compares every small ternary histogram with the oracle.
// Increasing BPS must consume a prefix of the same deterministic expansion, never shrink the area.
func TestVolumeProfile_ExhaustiveSmallHistograms(t *testing.T) {
	const maxSmallBins = 6
	const radix = 3
	targets := []int{1, 2500, 3333, 3334, 5000, 6667, 7000, 9999, 10000}
	count := 1
	for bins := 1; bins <= maxSmallBins; bins++ {
		count *= radix // Enumerate every vector of length bins with values 0, 1 or 2.
		for code := 0; code < count; code++ {
			volumes := make([]uint64, bins)
			remaining := code
			for i := range volumes {
				volumes[i] = uint64(remaining % radix)
				remaining /= radix
			}
			trades := makeTrades(-3, 2, volumes...)
			var previous *volumeprofile.Result
			for _, bps := range targets {
				opts := volumeprofile.Options{MinTick: -3, TicksPerBin: 2, Bins: bins, ValueAreaBPS: bps}
				compareOracle(t, trades, opts)
				got := mustCompute(t, trades, opts)
				// The POC and histogram never depend on the chosen coverage policy.
				if previous != nil && (got.POC != previous.POC || got.VAL > previous.VAL || got.VAH < previous.VAH || !slices.Equal(got.BinVolumes, previous.BinVolumes)) {
					t.Fatalf("non-nested VA: volumes=%v bps=%d previous=%+v got=%+v", volumes, bps, previous, got)
				}
				previous = got
			}
		}
	}
}

// TestVolumeProfile_AuctionFixtureOracle checks the full-size executable example against exact arithmetic.
// It independently verifies both coverage policies on the same frozen 100,000-record tape.
func TestVolumeProfile_AuctionFixtureOracle(t *testing.T) {
	opts := volumeprofile.Options{MinTick: 22000, TicksPerBin: 2, Bins: 32, ValueAreaBPS: 7000}
	trades := esOpeningTape(opts)
	mustEqualInt(t, len(trades), 100000, "ES-like fixture length")
	compareOracle(t, trades, opts)
	opts.ValueAreaBPS = 10000
	compareOracle(t, trades, opts)
}

// TestVolumeProfile_CompositeWideGrid proves that exact aggregate records preserve profiles on wide grids.
// It also distinguishes per-bin overflow from aggregate-total overflow across independently valid sessions.
func TestVolumeProfile_CompositeWideGrid(t *testing.T) {
	ctx := context.Background()
	opts := volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 3, ValueAreaBPS: 7000}
	a := []volumeprofile.Trade{{PriceTick: math.MinInt64, VolumeLots: 2}, {PriceTick: -1, VolumeLots: 3}}
	b := []volumeprofile.Trade{{PriceTick: -1, VolumeLots: 4}, {PriceTick: 0, VolumeLots: 5}}
	left, right := mustCompute(t, a, opts), mustCompute(t, b, opts)
	merged := make([]volumeprofile.Trade, opts.Bins)
	for k := range merged {
		// These small expected totals are representable; the coordinate itself needs safe decoding.
		lower, _, err := opts.BinBounds(k)
		if err != nil {
			t.Fatal(err)
		}
		merged[k] = volumeprofile.Trade{PriceTick: lower, VolumeLots: left.BinVolumes[k] + right.BinVolumes[k]}
	}
	pooled := append(slices.Clone(a), b...)
	mustResult(t, mustCompute(t, merged, opts), mustCompute(t, pooled, opts))
	compareOracle(t, pooled, opts)
	// Independently valid sessions may have an unrepresentable pooled total even with no bin carry.
	maxSession := mustCompute(t, []volumeprofile.Trade{{PriceTick: math.MinInt64, VolumeLots: math.MaxUint64}}, opts)
	oneSession := mustCompute(t, []volumeprofile.Trade{{PriceTick: 0, VolumeLots: 1}}, opts)
	mustFailure(ctx, t, []volumeprofile.Trade{
		{PriceTick: math.MinInt64, VolumeLots: maxSession.BinVolumes[0]},
		{PriceTick: 0, VolumeLots: oneSession.BinVolumes[2]},
	}, opts, volumeprofile.ErrOverflow)
}
