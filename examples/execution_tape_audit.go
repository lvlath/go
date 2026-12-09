//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Execution-quality and market-data completeness audit on two closed sessions.
// Every trade has one tick, integer lots and upstream aggressor classification.
// An Unknown record retains its volume in the price distribution but cannot be
// silently counted as signed aggressor flow. The caller joins trade and bar
// artifacts at explicit cutoffs; no inferred executions, fills or price targets.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/market/cvd"
	"github.com/lvlath/go/market/fvg"
	"github.com/lvlath/go/market/sessionlevels"
	"github.com/lvlath/go/market/volumeprofile"
	"github.com/lvlath/go/market/vwap"
	"github.com/lvlath/go/timeseries/series"
)

func run() error {
	ctx := context.Background()
	type fill struct {
		tick int64
		lots uint64
		side cvd.Side
	}
	tape := []fill{{100, 2, cvd.Buy}, {101, 4, cvd.Sell}, {102, 3, cvd.Unknown}, {102, 1, cvd.Buy}, {103, 2, cvd.Sell}, {104, 3, cvd.Buy}, {105, 1, cvd.Sell}, {105, 4, cvd.Buy}}
	n := len(tape)
	prices := make([]float64, n)
	weights := make([]float64, n)
	times := make([]int64, n)
	resets := make([]bool, n)
	flow := make([]cvd.Trade, n)
	profile := make([]volumeprofile.Trade, n)
	for i, t := range tape {
		prices[i] = float64(t.tick)
		weights[i] = float64(t.lots)
		times[i] = int64(i) * 1_000_000_000
		flow[i] = cvd.Trade{Side: t.side, Volume: t.lots}
		profile[i] = volumeprofile.Trade{PriceTick: t.tick, VolumeLots: t.lots}
		resets[i] = i == 0 || i == 4
	}
	if _, err := series.Validate(times, prices, series.GridOptions{CadenceNS: 1_000_000_000}); err != nil {
		return err
	}
	d, err := cvd.ComputeTracked(ctx, flow, resets, cvd.ExchangeAggressor)
	if err != nil {
		return err
	}
	w, err := vwap.ComputeDefault(ctx, prices, weights, resets)
	if err != nil {
		return err
	}
	opts := volumeprofile.Options{MinTick: 100, TicksPerBin: 1, Bins: 6, ValueAreaBPS: 7000}
	vp, err := volumeprofile.Compute(ctx, profile, opts)
	if err != nil {
		return err
	}
	// Four independently supplied, finalized OHLC bars (two per session).
	h := []float64{101, 102, 104, 105}
	l := []float64{100, 102, 103, 105}
	c := []float64{101, 102, 104, 105}
	sessions := []sessionlevels.Session{{Start: 0, End: 2, Complete: true}, {Start: 2, End: 4, Complete: true}}
	prior, err := sessionlevels.ComputeDefault(ctx, h, l, c, sessions)
	if err != nil {
		return err
	}
	gaps, err := fvg.DetectDefault(ctx, h, l)
	if err != nil {
		return err
	}
	if !vp.Valid || vp.TotalVolume != 20 || vp.POC != 5 || vp.VAL != 2 || vp.VAH != 5 {
		return fmt.Errorf("unexpected profile: %+v", vp)
	}
	if d.Cumulative[3] != -1 || d.UnknownVolume[3] != 3 || d.Complete[3] || d.Cumulative[7] != 4 || !d.Complete[7] {
		return fmt.Errorf("classified flow reconciliation failed")
	}
	if !w.Valid[3] || !w.Valid[7] || math.Abs(w.Values[3]-101.2) > 1e-12 || math.Abs(w.Values[7]-104.3) > 1e-12 {
		return fmt.Errorf("anchored weighted price mismatch")
	}
	if prior.Valid[0] || prior.Valid[1] || !prior.Valid[2] || prior.PreviousHigh[2] != 102 || prior.PreviousLow[2] != 100 || prior.PreviousClose[2] != 102 || len(gaps) != 2 || gaps[0].ConfirmedAt != 2 || gaps[1].ConfirmedAt != 3 {
		return fmt.Errorf("session or event availability mismatch")
	}
	lo, _, err := opts.BinBounds(vp.VAL)
	if err != nil {
		return err
	}
	_, hi, err := opts.BinBounds(vp.VAH)
	if err != nil {
		return err
	}
	fmt.Printf("executed lots=%d POC-bin=%d value-area=[%d,%d)\n", vp.TotalVolume, vp.POC, lo, hi)
	fmt.Printf("session 1: VWAP=%.2f delta=%d unknown=%d complete=%t\n", w.Values[3], d.Cumulative[3], d.UnknownVolume[3], d.Complete[3])
	fmt.Printf("session 2: VWAP=%.2f delta=%d unknown=%d complete=%t\n", w.Values[7], d.Cumulative[7], d.UnknownVolume[7], d.Complete[7])
	fmt.Printf("prior high=%.0f confirmed gap events=%d\n", prior.PreviousHigh[2], len(gaps))
	fmt.Printf("histogram lots=%v\n", vp.BinVolumes)
	fmt.Println("row tick lots side delta cumulative unknown VWAP")
	for i, t := range tape {
		side := map[cvd.Side]string{cvd.Buy: "buy", cvd.Sell: "sell", cvd.Unknown: "unknown"}[t.side]
		fmt.Printf("%3d %4d %4d %7s %5d %10d %7d %.4f\n", i, t.tick, t.lots, side, d.Delta[i], d.Cumulative[i], d.UnknownVolume[i], w.Values[i])
	}
	for _, g := range gaps {
		fmt.Printf("gap confirmed=%d direction=%d bounds=[%.2f,%.2f]\n", g.ConfirmedAt, g.Direction, g.Lower, g.Upper)
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Output:
	// executed lots=20 POC-bin=5 value-area=[102,106)
	// session 1: VWAP=101.20 delta=-1 unknown=3 complete=false
	// session 2: VWAP=104.30 delta=4 unknown=0 complete=true
	// prior high=102 confirmed gap events=2
	// histogram lots=[2 4 4 2 3 5]
	// row tick lots side delta cumulative unknown VWAP
	//   0  100    2     buy     2          2       0 100.0000
	//   1  101    4    sell    -4         -2       0 100.6667
	//   2  102    3 unknown     0         -2       3 101.1111
	//   3  102    1     buy     1         -1       3 101.2000
	//   4  103    2    sell    -2         -2       0 103.0000
	//   5  104    3     buy     3          1       0 103.6000
	//   6  105    1    sell    -1          0       0 103.8333
	//   7  105    4     buy     4          4       0 104.3000
	// gap confirmed=2 direction=1 bounds=[101.00,103.00]
	// gap confirmed=3 direction=1 bounds=[102.00,105.00]
}
