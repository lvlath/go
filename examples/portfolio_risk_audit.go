//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Portfolio operations: reconcile a cashflow-free marked NAV with settled cycles.
// The engineered ledger represents a desk with completed positions and no open marks.
// Returns are fractions of each preceding NAV; settled PnL is in integer cents.
// A drawdown witness, two risk ratios and profit factor measure different questions.
// No annualization, fitted strategy, execution or claim of future profitability.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/evaluation/drawdown"
	"github.com/lvlath/go/evaluation/profitfactor"
	"github.com/lvlath/go/evaluation/sharpe"
	"github.com/lvlath/go/evaluation/sortino"
	"github.com/lvlath/go/evaluation/tailrisk"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/series"
)

func run() error {
	ctx := context.Background()
	// 12 settled net outcomes; the first 4 are a losing incident followed by recovery.
	pnl := []int64{12000, -18000, -24000, 6000, 24000, 18000, -6000, 12000, -3000, 9000, 6000, -2000}
	equity := make([]float64, len(pnl)+1)
	equity[0] = 1000000 // cents, all amounts exact on this bounded fixture
	for i, p := range pnl {
		equity[i+1] = equity[i] + float64(p)
	}
	r, err := series.SimpleReturns(equity)
	if err != nil {
		return err
	}
	if r.Valid[0] {
		return fmt.Errorf("first return unexpectedly defined")
	}
	returns := r.Values[1:]
	funding := make([]float64, len(returns))
	for i, v := range returns {
		if !r.Valid[i+1] || math.Abs(v-float64(pnl[i])/equity[i]) > 1e-14 {
			return fmt.Errorf("return alignment at %d", i)
		}
	}
	dd, err := drawdown.Compute(ctx, equity)
	if err != nil {
		return err
	}
	sh, err := sharpe.ComputePopulation(ctx, returns, funding, 0)
	if err != nil {
		return err
	}
	so, err := sortino.ComputeDefault(ctx, returns, funding)
	if err != nil {
		return err
	}
	pf, err := profitfactor.Compute(ctx, pnl)
	if err != nil {
		return err
	}
	moments, err := stats.SummarizePopulation(returns)
	if err != nil {
		return err
	}
	// Independent small-fixture arithmetic. The package computes its own exact witnesses.
	if dd.PeakIndex != 1 || dd.TroughIndex != 3 || dd.RecoveryIndex != 6 || math.Abs(dd.Maximum-42000.0/1012000) > 1e-15 {
		return fmt.Errorf("unexpected drawdown: %+v", dd)
	}
	var lower float64
	for _, x := range returns {
		if x < 0 {
			lower += x * x
		}
	}
	if !sh.Valid || !so.Valid || !pf.Valid || sh.AnnualizedValid || so.AnnualizedValid || sh.Count != so.Count || sh.Count != len(returns) {
		return fmt.Errorf("risk report not eligible")
	}
	if math.Abs(sh.Value-moments.Mean/math.Sqrt(moments.Variance)) > 1e-12 || math.Abs(so.Value-moments.Mean/math.Sqrt(lower/float64(len(returns)))) > 1e-12 {
		return fmt.Errorf("independent moment reconciliation failed")
	}
	if pf.GrossProfitUnits != "87000" || pf.GrossLossUnits != "53000" || math.Abs(pf.Value-87.0/53) > 1e-14 {
		return fmt.Errorf("closed-cycle reconciliation: %+v", pf)
	}
	losses := make([]int64, len(pnl))
	for i, v := range pnl {
		losses[i] = -v
	}
	tail, err := tailrisk.Compute(ctx, losses, tailrisk.Level{Numerator: 7, Denominator: 8})
	if err != nil {
		return err
	}
	// Sorted upper losses: 24000 and 18000 cents. Worst 1.5 observations
	// have mean (24000 + .5*18000)/1.5 = 22000; quantile rank is 11.
	if !tail.Defined || tail.N != 12 || tail.Rank != 11 || tail.VaR != 18000 || tail.ESNumerator != "22000" || tail.ESDenominator != "1" {
		return fmt.Errorf("closed-cycle tail witness")
	}
	fmt.Printf("cycles=%d initial=%.0f final=%.0f cents\n", len(pnl), equity[0], equity[len(equity)-1])
	fmt.Printf("maximum drawdown=%.4f%% peak=%d trough=%d recovery=%d\n", dd.Maximum*100, dd.PeakIndex, dd.TroughIndex, dd.RecoveryIndex)
	fmt.Printf("profit=%s loss=%s PF=%.4f\n", pf.GrossProfitUnits, pf.GrossLossUnits, pf.Value)
	fmt.Printf("period Sharpe=%.6f Sortino=%.6f annualized=%t/%t\n", sh.Value, so.Value, sh.AnnualizedValid, so.AnnualizedValid)
	fmt.Printf("return mean=%.6f%% volatility=%.6f%%\n", 100*moments.Mean, 100*math.Sqrt(moments.Variance))
	fmt.Printf("cycle loss N=%d level=7/8 VaR=%d ES=%s/%s cents\n", tail.N, tail.VaR, tail.ESNumerator, tail.ESDenominator)
	fmt.Println("cycle  net PnL    NAV         return%    drawdown%")
	for i, x := range pnl {
		fmt.Printf("%5d %8d %10.0f %11.4f %11.4f\n", i+1, x, equity[i+1], 100*returns[i], 100*dd.Depth[i+1])
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Output:
	// cycles=12 initial=1000000 final=1034000 cents
	// maximum drawdown=4.1502% peak=1 trough=3 recovery=6
	// profit=87000 loss=53000 PF=1.6415
	// period Sharpe=0.212399 Sortino=0.324565 annualized=false/false
	// return mean=0.288234% volatility=1.357040%
	// cycle loss N=12 level=7/8 VaR=18000 ES=22000/1 cents
	// cycle  net PnL    NAV         return%    drawdown%
	//     1    12000    1012000      1.2000      0.0000
	//     2   -18000     994000     -1.7787      1.7787
	//     3   -24000     970000     -2.4145      4.1502
	//     4     6000     976000      0.6186      3.5573
	//     5    24000    1000000      2.4590      1.1858
	//     6    18000    1018000      1.8000      0.0000
	//     7    -6000    1012000     -0.5894      0.5894
	//     8    12000    1024000      1.1858      0.0000
	//     9    -3000    1021000     -0.2930      0.2930
	//    10     9000    1030000      0.8815      0.0000
	//    11     6000    1036000      0.5825      0.0000
	//    12    -2000    1034000     -0.1931      0.1931
}
