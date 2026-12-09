// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test protects extreme signed grid and volume domains.
package volumeprofile_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/market/volumeprofile"
)

// TestVolumeProfile_BinSwitchAndRangeErrors anchors half-open price admission and exact shared-boundary projection.
// Out-of-range zero-lot records must be rejected in the same class as positive lots.
func TestVolumeProfile_BinSwitchAndRangeErrors(t *testing.T) {
	opts := volumeprofile.Options{MinTick: -4, TicksPerBin: 2, Bins: 4, ValueAreaBPS: 7000}
	trades := []volumeprofile.Trade{{PriceTick: -4, VolumeLots: 1}, {PriceTick: -3, VolumeLots: 1}, {PriceTick: -2, VolumeLots: 1}, {PriceTick: 3, VolumeLots: 1}}
	mustResult(t, mustCompute(t, trades, opts), expected([]uint64{2, 1, 0, 1}, 4, 0, 0, 1))
	for _, price := range []int64{-5, 4} {
		for _, volume := range []uint64{0, 1} {
			mustFailure(context.Background(), t, []volumeprofile.Trade{{PriceTick: price, VolumeLots: volume}}, opts, volumeprofile.ErrRange)
		}
	}
}

// TestVolumeProfile_WideRangeMinInt64 exercises representable endpoints with unrepresentable signed spans.
// The full product and exact signed endpoint, not intermediate signed arithmetic, govern admission.
func TestVolumeProfile_WideRangeMinInt64(t *testing.T) {
	opts := volumeprofile.Options{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 2, ValueAreaBPS: 7000}
	mustResult(t, mustCompute(t, []volumeprofile.Trade{{PriceTick: -1, VolumeLots: 1}}, opts), expected([]uint64{0, 1}, 1, 1, 1, 1))
	mustFailure(context.Background(), t, []volumeprofile.Trade{{PriceTick: 0}}, opts, volumeprofile.ErrRange)
	// 3*2^62 is wider than MaxInt64, U=2^62; positive ticks exercise unsigned distance.
	opts.Bins = 3
	trades := []volumeprofile.Trade{{PriceTick: math.MinInt64, VolumeLots: 1}, {PriceTick: -1, VolumeLots: 2}, {PriceTick: 0, VolumeLots: 4}, {PriceTick: (1 << 62) - 1, VolumeLots: 8}}
	mustResult(t, mustCompute(t, trades, opts), expected([]uint64{1, 2, 12}, 15, 2, 2, 2))
	compareOracle(t, trades, opts)
	mustFailure(context.Background(), t, []volumeprofile.Trade{{PriceTick: 1 << 62}}, opts, volumeprofile.ErrRange)
	// U=MaxInt64, and max-1 is legal; the exclusive endpoint is not.
	opts = volumeprofile.Options{MinTick: math.MinInt64 + 1, TicksPerBin: math.MaxInt64, Bins: 2, ValueAreaBPS: 10000}
	trades = []volumeprofile.Trade{{PriceTick: math.MinInt64 + 1, VolumeLots: 2}, {PriceTick: -1, VolumeLots: 3}, {PriceTick: 0, VolumeLots: 4}, {PriceTick: math.MaxInt64 - 1, VolumeLots: 5}}
	mustResult(t, mustCompute(t, trades, opts), expected([]uint64{5, 9}, 14, 1, 0, 1))
	compareOracle(t, trades, opts)
	mustFailure(context.Background(), t, []volumeprofile.Trade{{PriceTick: math.MaxInt64}}, opts, volumeprofile.ErrRange)
	for _, overflow := range []volumeprofile.Options{
		{MinTick: math.MaxInt64, TicksPerBin: 1, Bins: 1, ValueAreaBPS: 1},
		{MinTick: math.MinInt64, TicksPerBin: 1 << 62, Bins: 4, ValueAreaBPS: 1},
		{MinTick: math.MinInt64, TicksPerBin: math.MaxInt64, Bins: 65536, ValueAreaBPS: 1},
		{MinTick: 1, TicksPerBin: math.MaxInt64, Bins: 1, ValueAreaBPS: 1},
	} {
		mustFailure(context.Background(), t, nil, overflow, volumeprofile.ErrOverflow)
		compareOracle(t, nil, overflow)
	}
}

// TestVolumeProfile_GlobalRangePrecedence places an invalid zero-lot record after an overflowing volume prefix.
// Complete price admission must reject ErrRange before any accumulation, unless the grid itself is invalid.
func TestVolumeProfile_GlobalRangePrecedence(t *testing.T) {
	trades := []volumeprofile.Trade{{PriceTick: 0, VolumeLots: math.MaxUint64}, {PriceTick: 0, VolumeLots: 1}, {PriceTick: 4, VolumeLots: 0}}
	mustFailure(context.Background(), t, trades, optsFor(4, 7000), volumeprofile.ErrRange)
	mustFailure(context.Background(), t, trades, volumeprofile.Options{MinTick: math.MaxInt64, TicksPerBin: 1, Bins: 1, ValueAreaBPS: 7000}, volumeprofile.ErrOverflow)
}

// TestVolumeProfile_CeilingAndThresholdBoundary distinguishes ceiling from floor at an indivisible lot threshold.
// A near-MaxUint64 profile also forces real expansion instead of a trivial single-bin success.
func TestVolumeProfile_CeilingAndThresholdBoundary(t *testing.T) {
	// Exact target is ceil(3*3334/10000)=2, not floor=1.
	vols := []uint64{1, 1, 1}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(3, 3334)), expected(vols, 3, 0, 0, 1))
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(3, 3333)), expected(vols, 3, 0, 0, 0))
	// Force a real expansion at a high target whose naive product overflows.
	vols = []uint64{math.MaxUint64 / 3, math.MaxUint64 / 3, math.MaxUint64 / 3}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(3, 9999)), expected(vols, math.MaxUint64, 0, 0, 2))
}

// TestVolumeProfile_MaxTotalCeilingWitnesses distinguishes the exact target
// from a target one lot below it. Expected targets were independently derived
// from the full-width mathematical product (MaxUint64 * BPS + 9999) / 10000.
func TestVolumeProfile_MaxTotalCeilingWitnesses(t *testing.T) {
	for _, tc := range []struct {
		bps    int
		target uint64
	}{
		{5001, 9225216711262146763},
		{7000, 12912720851596686131},
		{9999, 18444899399302180660},
	} {
		opts := optsFor(2, tc.bps)
		at := []uint64{tc.target, math.MaxUint64 - tc.target}
		below := []uint64{tc.target - 1, math.MaxUint64 - (tc.target - 1)}
		mustResult(t, mustCompute(t, makeTrades(0, 1, at...), opts), expected(at, math.MaxUint64, 0, 0, 0))
		mustResult(t, mustCompute(t, makeTrades(0, 1, below...), opts), expected(below, math.MaxUint64, 0, 0, 1))
		compareOracle(t, makeTrades(0, 1, at...), opts)
		compareOracle(t, makeTrades(0, 1, below...), opts)
	}
}
