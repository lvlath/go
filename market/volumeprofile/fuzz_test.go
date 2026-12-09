// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test exercises both dense small profiles and arbitrary signed
// coordinates / full-width unsigned lots against the independent oracle.
package volumeprofile_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/lvlath/go/market/volumeprofile"
)

// FuzzVolumeProfile_SmallOracle mutates small nonnegative histograms, signed origins and explicit widths.
// Every admitted result is compared to an independent big.Int oracle.
func FuzzVolumeProfile_SmallOracle(f *testing.F) {
	f.Add(int16(-4), uint8(2), uint16(7000), []byte{1, 4, 3, 2})
	f.Add(int16(0), uint8(1), uint16(10000), []byte{1, 0, 4, 0, 2})
	f.Add(int16(0), uint8(1), uint16(5000), []byte{2, 5, 2, 5})
	f.Add(int16(-50), uint8(5), uint16(1), []byte{0, 0, 0})
	f.Fuzz(func(t *testing.T, origin int16, w uint8, bps uint16, data []byte) {
		if len(data) == 0 || len(data) > 128 {
			return
		}
		opts := volumeprofile.Options{MinTick: int64(origin), TicksPerBin: 1 + int64(w), Bins: len(data), ValueAreaBPS: 1 + int(bps)%10000}
		trades := make([]volumeprofile.Trade, len(data))
		for i, v := range data {
			trades[i] = volumeprofile.Trade{PriceTick: opts.MinTick + int64(i)*opts.TicksPerBin + int64(v)%opts.TicksPerBin, VolumeLots: uint64(v)}
		}
		compareOracle(t, trades, opts)
	})
}

// FuzzVolumeProfile_WideOracle mutates full-width signed coordinates and unsigned volumes.
// It probes both admitted and rejected grids while bounding fixture allocation independently.
func FuzzVolumeProfile_WideOracle(f *testing.F) {
	data := make([]byte, 16)
	binary.LittleEndian.PutUint64(data, math.MaxUint64) // -1 tick
	binary.LittleEndian.PutUint64(data[8:], math.MaxUint64)
	f.Add(int64(math.MinInt64), int64(1<<62), uint16(3), uint16(9999), data)
	f.Add(int64(math.MaxInt64), int64(1), uint16(1), uint16(1), []byte{})
	f.Add(int64(-5), int64(1), uint16(10), uint16(7000), data)
	f.Fuzz(func(t *testing.T, origin, width int64, bins, bps uint16, raw []byte) {
		if len(raw) > 1024 {
			return
		}
		// Cap fuzz setup independently of production; max-grid behavior is tested separately.
		opts := volumeprofile.Options{MinTick: origin, TicksPerBin: width, Bins: int(bins) % 129, ValueAreaBPS: int(bps)}
		trades := make([]volumeprofile.Trade, len(raw)/16)
		for i := range trades {
			p := raw[16*i:]
			trades[i] = volumeprofile.Trade{PriceTick: int64(binary.LittleEndian.Uint64(p)), VolumeLots: binary.LittleEndian.Uint64(p[8:])}
		}
		compareOracle(t, trades, opts)
	})
}

// FuzzOptions_BinBoundsOracle checks the new coordinate query against arbitrary-precision endpoints.
// Seeds include both integer extrema, an unsigned-only span, bad indices and invalid scalar options.
func FuzzOptions_BinBoundsOracle(f *testing.F) {
	f.Add(int64(math.MinInt64), int64(1<<62), uint32(3), uint16(7000), int32(2))
	f.Add(int64(math.MinInt64+1), int64(math.MaxInt64), uint32(2), uint16(10000), int32(1))
	// Preserve the signed residual at a maximum endpoint and a positive lower edge.
	f.Add(int64(-3), int64((1<<62)+1), uint32(2), uint16(10000), int32(1))
	f.Add(int64(math.MinInt64+1), int64(1<<62), uint32(3), uint16(7000), int32(2))
	f.Add(int64(math.MaxInt64), int64(1), uint32(1), uint16(7000), int32(0))
	f.Add(int64(-5), int64(4), uint32(3), uint16(1), int32(1))
	f.Add(int64(0), int64(1), uint32(1), uint16(1), int32(-1))
	f.Add(int64(-65536), int64(2), uint32(65536), uint16(7000), int32(65535))
	f.Fuzz(func(t *testing.T, minTick, width int64, bins uint32, bps uint16, index int32) {
		// No histogram is allocated: the bound-query domain includes the full bin limit and invalid counts.
		opts := volumeprofile.Options{MinTick: minTick, TicksPerBin: width, Bins: int(bins % 65538), ValueAreaBPS: int(bps)}
		compareBoundsOracle(t, opts, int(index))
	})
}
