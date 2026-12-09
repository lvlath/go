//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Operations risk: separate demand-level forecasts, serial dependence diagnostics,
// and conditional variance of returns. A fixed ARIMA order is explicit; ACF/PACF
// screen lag structure but do not choose orders or certify forecasts. GJR-GARCH
// uses earlier variance and observed shocks, never a future return.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/econometrics/arima"
	"github.com/lvlath/go/econometrics/gjrgarch"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/acf"
	"github.com/lvlath/go/timeseries/pacf"
	"github.com/lvlath/go/timeseries/series"
)

func run() error {
	ctx := context.Background()
	levels := []float64{200, 204, 207, 211, 215, 218, 222, 225, 229, 233, 236, 240, 244, 247, 251, 254}
	// Freeze 13 training levels; final three are matured holdout outcomes.
	train := levels[:13]
	d, err := series.Difference(train, 1)
	if err != nil {
		return err
	}
	if d.Valid[0] {
		return fmt.Errorf("unexpected first difference")
	}
	for i := 1; i < len(d.Valid); i++ {
		if !d.Valid[i] {
			return fmt.Errorf("missing training difference %d", i)
		}
	}
	diff := d.Values[1:]
	ac, err := acf.ComputeDefault(diff, 3)
	if err != nil {
		return err
	}
	pc, err := pacf.ComputeCentered(ctx, diff, 3)
	if err != nil {
		return err
	}
	if ac.PairCounts[3] != len(diff)-3 || len(pc.Values) != 4 || math.Abs(ac.Values[1]-pc.Values[1]) > 1e-10 {
		return fmt.Errorf("lag diagnostics incompatible")
	}
	fit, err := arima.FitIntegrated(ctx, train, 1, true)
	if err != nil {
		return err
	}
	fc, err := fit.Model.Forecast(ctx, train, 3)
	if err != nil {
		return err
	}
	losses := make([]float64, 3)
	for i := range losses {
		losses[i] = math.Abs(fc.Mean[i] - levels[13+i])
		if fc.Variance[i] < 0 {
			return fmt.Errorf("negative innovation variance")
		}
	}
	report, err := stats.SummarizePopulation(losses)
	if err != nil {
		return err
	}
	// The baseline repeats the last observation at the same frozen origin and
	// horizons as the three candidate forecasts. No holdout value enters either.
	baseline := []float64{train[len(train)-1], train[len(train)-1], train[len(train)-1]}
	matched, err := pairedloss.Score(ctx, levels[len(train):], fc.Mean, baseline, nil, nil, nil)
	if err != nil {
		return err
	}
	if !matched.LossDefined || !matched.CoverageDefined || matched.Coverage != 1 ||
		matched.PairedCount != 3 || math.Abs(matched.ModelMAE-report.Mean) > 1e-8 ||
		math.Abs(matched.BaseMAE-20.0/3) > 1e-8 || math.Abs(matched.Gain-6) > 1e-8 {
		return fmt.Errorf("matched holdout evidence: %+v", matched.Summary)
	}
	r, err := series.LogReturns(train)
	if err != nil {
		return err
	}
	if r.Valid[0] {
		return fmt.Errorf("unexpected first return")
	}
	for i := 1; i < len(r.Valid); i++ {
		if !r.Valid[i] {
			return fmt.Errorf("missing return %d", i)
		}
	}
	returns := r.Values[1:]
	model, err := gjrgarch.New(gjrgarch.Parameters{Mean: 0, Omega: 0.00002, Alpha: 0.08, Gamma: 0.15, Beta: 0.72})
	if err != nil {
		return err
	}
	v, err := model.FilterStationary(ctx, returns)
	if err != nil {
		return err
	}
	neg, err := model.InitialState(-0.03, v[len(v)-1])
	if err != nil {
		return err
	}
	pos, err := model.InitialState(0.03, v[len(v)-1])
	if err != nil {
		return err
	}
	down, err := model.ForecastNextVariance(neg)
	if err != nil {
		return err
	}
	up, err := model.ForecastNextVariance(pos)
	if err != nil {
		return err
	}
	if math.Abs(fc.Mean[2]-255) > 1e-8 || math.Abs(report.Mean-2.0/3) > 1e-8 || !(down > up && up > 0) {
		return fmt.Errorf("holdout or leverage check failed: %g %g", fc.Mean[2], report.Mean)
	}
	fmt.Printf("training=%d heldout=%d ARIMA day+3=%.1f mean absolute error=%.3f\n", len(train), len(losses), fc.Mean[2], report.Mean)
	fmt.Println("lag  pairs  ACF       PACF      prediction variance")
	for i := range ac.Values {
		fmt.Printf("%3d %6d %+.6f %+.6f %.6f\n", i, ac.PairCounts[i], ac.Values[i], pc.Values[i], pc.PredictionVariance[i])
	}
	for i, y := range fc.Mean {
		fmt.Printf("day+%d forecast=%.3f actual=%.3f abs error=%.3f variance=%.6f\n", i+1, y, levels[len(train)+i], losses[i], fc.Variance[i])
	}
	fmt.Printf("matched=%d model MAE=%.3f baseline MAE=%.3f gain=%+.3f coverage=%.2f%%\n", matched.PairedCount, matched.ModelMAE, matched.BaseMAE, matched.Gain, 100*matched.Coverage)
	fmt.Printf("GJR next variance: negative shock=%.8f positive shock=%.8f ratio=%.4f\n", down, up, down/up)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// training=13 heldout=3 ARIMA day+3=255.0 mean absolute error=0.667
	// matched=3 model MAE=0.667 baseline MAE=6.667 gain=+6.000 coverage=100.00%
}
