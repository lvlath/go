// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test anchors exact output, deterministic cancellation,
// permutation, ownership and concurrent calls exclusively through the public API.
package volumeprofile_test

import (
	"context"
	"math"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/market/volumeprofile"
)

// TestVolumeProfile_GoldenBase anchors the exact four-bin result and a 70-percent target.
// The canonical POC alone is insufficient; the right neighbor reaches exactly seven lots.
func TestVolumeProfile_GoldenBase(t *testing.T) {
	vols := []uint64{1, 4, 3, 2}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(4, 7000)), expected(vols, 10, 1, 1, 2))
}

// TestVolumeProfile_POCTieAndNeighborTie fixes the two distinct lowest-index tie rules.
// The first maximum seeds POC and the equal left neighbor completes the exact ceiling target.
func TestVolumeProfile_POCTieAndNeighborTie(t *testing.T) {
	vols := []uint64{2, 5, 2, 5}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(4, 5000)), expected(vols, 14, 1, 0, 1))
}

// TestVolumeProfile_EmptyNeighbors forces traversal through empty neighboring bins.
// A left zero tie must not be skipped even when the next occupied price is on the right.
func TestVolumeProfile_EmptyNeighbors(t *testing.T) {
	vols := []uint64{1, 0, 4, 0, 2}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(5, 10000)), expected(vols, 7, 2, 0, 4))
	// A zero tie must take left even when the next nonzero bin is on the right.
	vols = []uint64{0, 0, 5, 0, 4}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(5, 8000)), expected(vols, 9, 2, 0, 4))
}

// TestVolumeProfile_ExtremeEmptyBins confirms that full coverage does not require all grid bins.
// A single occupied bin already meets the target and must stop expansion immediately.
func TestVolumeProfile_ExtremeEmptyBins(t *testing.T) {
	vols := []uint64{0, 5, 0}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(3, 10000)), expected(vols, 5, 1, 1, 1))
}

// TestVolumeProfile_EmptyNoVolume distinguishes successful no-volume profiles from failures.
// Nil, non-nil empty and zero-lot inputs must each own a full zero histogram.
func TestVolumeProfile_EmptyNoVolume(t *testing.T) {
	for _, trades := range [][]volumeprofile.Trade{nil, {}, makeTrades(0, 1, 0, 0, 0)} {
		mustResult(t, mustCompute(t, trades, optsFor(3, 7000)), expected([]uint64{0, 0, 0}, 0, -1, -1, -1))
	}
}

// TestVolumeProfile_MaxUint64Lots protects the exact unsigned volume representation at its upper limit.
// An additional lot must fail both same-bin and cross-bin accumulation without wraparound.
func TestVolumeProfile_MaxUint64Lots(t *testing.T) {
	ctx := context.Background()
	trades := makeTrades(0, 1, math.MaxUint64)
	mustResult(t, mustCompute(t, trades, optsFor(1, 9999)), expected([]uint64{math.MaxUint64}, math.MaxUint64, 0, 0, 0))
	mustFailure(ctx, t, append(trades, volumeprofile.Trade{PriceTick: 0, VolumeLots: 1}), optsFor(1, 9999), volumeprofile.ErrOverflow)
	mustFailure(ctx, t, append(trades, volumeprofile.Trade{PriceTick: 1, VolumeLots: 1}), optsFor(2, 9999), volumeprofile.ErrOverflow)
	// A one-lot deficit at 10000 BPS cannot be rounded away, even at MaxUint64.
	vols := []uint64{math.MaxUint64 - 1, 1}
	mustResult(t, mustCompute(t, makeTrades(0, 1, vols...), optsFor(2, 10000)), expected(vols, math.MaxUint64, 0, 0, 1))
	for _, bps := range []int{1, 2, 4999, 5000, 5001, 9999, 10000} {
		compareOracle(t, makeTrades(0, 1, math.MaxUint64/2, math.MaxUint64/2+1), optsFor(2, bps))
	}
}

// TestVolumeProfile_PermutationInvariance reorders and subdivides exact executions without changing the result.
// It checks the entire result artifact and confirms the source slice is not mutated.
func TestVolumeProfile_PermutationInvariance(t *testing.T) {
	opts := volumeprofile.Options{MinTick: -20, TicksPerBin: 2, Bins: 16, ValueAreaBPS: 7000}
	trades := denseTrades(1000, opts.Bins, opts.MinTick, opts.TicksPerBin)
	before := slices.Clone(trades)
	want := mustCompute(t, trades, opts)
	if !slices.Equal(trades, before) {
		t.Fatal("input mutated")
	}
	rng := rand.New(rand.NewSource(40))
	for i := 0; i < 40; i++ {
		rng.Shuffle(len(trades), func(i, j int) { trades[i], trades[j] = trades[j], trades[i] })
		mustResult(t, mustCompute(t, trades, opts), want)
	}
	// Split one record into two exact contributions on the same tick.
	split := slices.Clone(trades)
	v := split[0].VolumeLots
	split[0].VolumeLots = v / 2
	split = append(split, volumeprofile.Trade{PriceTick: split[0].PriceTick, VolumeLots: v - v/2})
	mustResult(t, mustCompute(t, split, opts), want)
}

// TestResult_IsNilInterface checks the reflect-free structural core.Nilable convention.
// A typed-nil result differs from both a non-nil zero value and a successful no-volume profile.
func TestResult_IsNilInterface(t *testing.T) {
	var r *volumeprofile.Result
	var carrier nilable = r
	mustNilState(t, carrier, true, "typed nil")
	mustNilState(t, nil, true, "nil interface")
	mustNilState(t, 1, false, "ordinary value")
	mustNilState(t, &volumeprofile.Result{}, false, "zero value")
	mustNilState(t, mustCompute(t, nil, optsFor(1, 7000)), false, "no_volume")
}

// TestVolumeProfile_OptionsAndContext fixes admission order and all explicit scalar domains.
// A canceled or nil context takes precedence over invalid options and data.
func TestVolumeProfile_OptionsAndContext(t *testing.T) {
	ctx := context.Background()
	for _, opts := range []volumeprofile.Options{
		{}, {TicksPerBin: -1, Bins: 1, ValueAreaBPS: 1}, optsFor(0, 7000), optsFor(-1, 7000),
		optsFor(65537, 7000), optsFor(1, 0), optsFor(1, -1), optsFor(1, 10001),
		{MinTick: math.MaxInt64, TicksPerBin: 1, Bins: 1, ValueAreaBPS: 10001},
	} {
		mustFailure(ctx, t, nil, opts, volumeprofile.ErrInvalidOption)
	}
	mustFailure(nil, t, nil, volumeprofile.Options{}, volumeprofile.ErrNilContext)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	mustFailure(canceled, t, nil, volumeprofile.Options{}, context.Canceled)
	expired, stop := context.WithDeadline(ctx, time.Unix(0, 0))
	defer stop()
	mustFailure(expired, t, nil, optsFor(1, 1), context.DeadlineExceeded)
	mustEqualInt(t, len(mustCompute(t, nil, optsFor(65536, 1)).BinVolumes), 65536, "maximum bins")
}

// TestVolumeProfile_CancellationPhases injects deterministic cancellation into every long computation phase.
// A phase-local poll and the final publication gate must discard all partial data.
func TestVolumeProfile_CancellationPhases(t *testing.T) {
	opts := optsFor(4097, 10000)
	trades := make([]volumeprofile.Trade, 2049)
	trades[0] = volumeprofile.Trade{PriceTick: 0, VolumeLots: 2}
	trades[len(trades)-1] = volumeprofile.Trade{PriceTick: 4096, VolumeLots: 1}
	for _, tc := range []struct {
		name string
		at   int
	}{
		{"price_validation", 3}, {"accumulation", 6}, {"poc_scan", 9}, {"area_expansion", 14}, {"publication", 17},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, cancel := context.WithCancel(context.Background())
			defer cancel()
			ctx := &pollContext{Context: base, cancel: cancel, at: tc.at}
			mustFailure(ctx, t, trades, opts, context.Canceled)
			mustEqualInt(t, ctx.calls, tc.at, "poll count at cancellation")
		})
	}
	base, cancel := context.WithCancel(context.Background())
	defer cancel()
	mustFailure(&pollContext{Context: base, cancel: cancel, at: 2}, t, nil, opts, context.Canceled)
}

// TestVolumeProfile_OwnershipAndConcurrency checks independent result storage under concurrent immutable input reads.
// Mutation of one returned histogram or later mutation of input must not affect other results.
func TestVolumeProfile_OwnershipAndConcurrency(t *testing.T) {
	opts := optsFor(64, 7000)
	trades := denseTrades(8192, opts.Bins, 0, 1)
	before := slices.Clone(trades)
	want := mustCompute(t, trades, opts)
	const workers = 8
	type outcome struct {
		result *volumeprofile.Result
		err    error
	}
	ch := make(chan outcome, workers)
	for i := 0; i < workers; i++ {
		go func() {
			r, err := volumeprofile.Compute(context.Background(), trades, opts)
			ch <- outcome{r, err}
		}()
	}
	results := make([]*volumeprofile.Result, 0, workers)
	for i := 0; i < workers; i++ {
		out := <-ch
		if out.err != nil {
			t.Fatal(out.err)
		}
		mustResult(t, out.result, want)
		results = append(results, out.result)
	}
	results[0].BinVolumes[0] = math.MaxUint64
	for _, r := range results[1:] {
		mustResult(t, r, want)
	}
	mustResult(t, mustCompute(t, trades, opts), want)
	if !slices.Equal(trades, before) {
		t.Fatal("input mutated by independent calls")
	}
	trades[0].VolumeLots = 0
	mustResult(t, results[1], want)
	// Empty outputs also own their backing storage.
	a, b := mustCompute(t, nil, opts), mustCompute(t, nil, opts)
	a.BinVolumes[0] = 1
	mustEqualBool(t, b.BinVolumes[0] == 0, true, "empty detachment")
}

// TestVolumeProfile_IndependentOracle compares randomized small execution tapes with arbitrary-precision reference math.
// A fixed seed makes input geometry, volumes and failure diagnostics reproducible.
func TestVolumeProfile_IndependentOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(20261124))
	for i := 0; i < 1500; i++ {
		opts := volumeprofile.Options{MinTick: int64(rng.Intn(121) - 60), TicksPerBin: int64(1 + rng.Intn(8)), Bins: 1 + rng.Intn(40), ValueAreaBPS: 1 + rng.Intn(10000)}
		trades := make([]volumeprofile.Trade, rng.Intn(100))
		span := opts.TicksPerBin * int64(opts.Bins)
		for j := range trades {
			trades[j] = volumeprofile.Trade{PriceTick: opts.MinTick + rng.Int63n(span), VolumeLots: uint64(rng.Intn(30))}
		}
		compareOracle(t, trades, opts)
	}
}
