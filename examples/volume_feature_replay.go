//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Exchange adapter replay audit: OHLCV with observed zero-volume bars and
// explicit close/high/low geometry. MFI, OBV and A/D are separate volume proxies;
// none reconstructs the trade-side tape. Verify the same finalized input against
// all three incremental interfaces before publishing a combined feature record.
package main

import (
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/indicators/ad"
	"github.com/lvlath/go/indicators/mfi"
	"github.com/lvlath/go/indicators/obv"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/series"
)

func run() error {
	closes := []float64{100, 102, 100, 98, 100, 103, 102, 104, 104, 101, 100, 105}
	volume := []float64{120, 170, 0, 200, 150, 240, 0, 180, 90, 160, 120, 250}
	n := len(closes)
	times := make([]int64, n)
	mm := make([]mfi.Bar, n)
	oo := make([]obv.Bar, n)
	aa := make([]ad.Bar, n)
	for i, c := range closes {
		times[i] = int64(i) * 60_000_000_000
		o := c
		if i > 0 {
			o = closes[i-1]
		}
		h, l := math.Max(o, c)+1, math.Min(o, c)-1
		mm[i] = mfi.Bar{Open: o, High: h, Low: l, Close: c, Volume: volume[i]}
		oo[i] = obv.Bar{Open: o, High: h, Low: l, Close: c, Volume: volume[i]}
		aa[i] = ad.Bar{Open: o, High: h, Low: l, Close: c, Volume: volume[i]}
	}
	if _, err := series.Validate(times, closes, series.GridOptions{CadenceNS: 60_000_000_000}); err != nil {
		return err
	}
	const period = 3
	mb, err := mfi.ComputeCandles(mm, mfi.Options{Period: period})
	if err != nil {
		return err
	}
	ob, err := obv.ComputeCandles(oo)
	if err != nil {
		return err
	}
	ab, err := ad.ComputeCandles(aa)
	if err != nil {
		return err
	}
	ms, err := mfi.NewPeriod(period)
	if err != nil {
		return err
	}
	osr := obv.New()
	as := ad.New()
	ready := make([]float64, 0, n-period)
	expectedOBV := 0.0
	for i := range closes {
		mv, mok, err := ms.Push(mm[i])
		if err != nil {
			return err
		}
		ov, ook, err := osr.Push(oo[i])
		if err != nil {
			return err
		}
		av, aok, err := as.Push(aa[i])
		if err != nil {
			return err
		}
		if i > 0 {
			if closes[i] > closes[i-1] {
				expectedOBV += volume[i]
			} else if closes[i] < closes[i-1] {
				expectedOBV -= volume[i]
			}
		}
		if mok != mb.Valid[i] || ook != ob.Valid[i] || aok != ab.Valid[i] || math.Float64bits(mv) != math.Float64bits(mb.Values[i]) || math.Float64bits(ov) != math.Float64bits(ob.Values[i]) || math.Float64bits(av) != math.Float64bits(ab.Values[i]) || ov != expectedOBV {
			return fmt.Errorf("replay mismatch at %d", i)
		}
		if mok && ook && aok {
			ready = append(ready, mv)
		}
	}
	summary, err := stats.SummarizePopulation(ready)
	if err != nil {
		return err
	}
	if len(ready) != n-period || summary.Min < 0 || summary.Max > 100 || expectedOBV != 510 {
		return fmt.Errorf("feature admission mismatch: %g", expectedOBV)
	}
	zeroVolume := 0
	for _, v := range volume {
		if v == 0 {
			zeroVolume++
		}
	}
	fmt.Printf("bars=%d observed zero-volume=%d joint-ready=%d OBV=%.0f\n", n, zeroVolume, len(ready), ob.Values[n-1])
	fmt.Println("bar  close    volume     MFI       OBV       A/D")
	for i, c := range closes {
		value := "NA"
		if mb.Valid[i] {
			value = fmt.Sprintf("%.3f", mb.Values[i])
		}
		fmt.Printf("%3d %7.2f %8.0f %9s %9.3f %9.3f\n", i, c, volume[i], value, ob.Values[i], ab.Values[i])
	}
	fmt.Printf("ready MFI mean=%.4f min=%.4f max=%.4f\n", summary.Mean, summary.Min, summary.Max)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// bars=12 observed zero-volume=2 joint-ready=9 OBV=510
}
