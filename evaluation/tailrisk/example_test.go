// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk_test illustrates independent cohorts and exact boundary evidence.
// This file keeps synthetic units and expected stdout reproducible.
package tailrisk_test

import (
	"context"
	"fmt"
	"github.com/lvlath/go/evaluation/tailrisk"
	"math"
)

// ExampleCompute_stockout reports the cost of twelve replenishment cycles.
func ExampleCompute_stockout() {
	losses := []int64{0, 0, 20, 0, 40, 60, 0, 20, 80, 0, 120, 120}
	r, e := tailrisk.Compute(context.Background(), losses, tailrisk.Level{Numerator: 7, Denominator: 8})
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("cycles=%d VaR=%d ES=%s/%s boundary=%s\n", r.N, r.VaR, r.ESNumerator, r.ESDenominator, r.BoundaryMass)
	// Output:
	// cycles=12 VaR=120 ES=120/1 boundary=12
}

// ExampleCompute_insurance includes zero-claim policies rather than dropping them.
func ExampleCompute_insurance() {
	losses := []int64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 500, 1500}
	r, e := tailrisk.Compute(context.Background(), losses, tailrisk.Level{Numerator: 3, Denominator: 4})
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("policies=%d VaR=%d ties=%d ES=%s/%s\n", r.N, r.VaR, r.Tied, r.ESNumerator, r.ESDenominator)
	// Output:
	// policies=12 VaR=0 ties=10 ES=2000/3
}

// ExampleCompute_profit converts admitted PnL to signed losses without overflow.
func ExampleCompute_profit() {
	pnl := []int64{9, 8, 7, 6, 5, 4, 3, 2, 1, 8, 6, 4}
	losses := make([]int64, len(pnl))
	for i, v := range pnl {
		if v == math.MinInt64 {
			fmt.Println("loss conversion overflow")
			return
		}
		losses[i] = -v
	}
	r, e := tailrisk.Compute(context.Background(), losses, tailrisk.Level{Numerator: 3, Denominator: 4})
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("VaR=%d ES=%s/%s\n", r.VaR, r.ESNumerator, r.ESDenominator)
	// Output:
	// VaR=-4 ES=-2/1
}

// ExampleCompute_money retains integer micro-USDT evidence alongside display units.
func ExampleCompute_money() {
	losses := []int64{-300000, 0, 10000, 20000, 10000, 40000, 50000, 100000, 200000, 300000, 900000, 1200000}
	r, e := tailrisk.Compute(context.Background(), losses, tailrisk.Level{Numerator: 3, Denominator: 4})
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("VaR=%d micro-USDT ES=%.6f USDT\n", r.VaR, r.ES/1000000)
	// Output:
	// VaR=200000 micro-USDT ES=0.800000 USDT
}

// ExampleCompute_levels compares confidence levels without averaging reports.
func ExampleCompute_levels() {
	losses := []int64{-5, -3, 0, 0, 1, 2, 3, 4, 5, 6, 10, 10}
	for _, l := range []tailrisk.Level{{Numerator: 3, Denominator: 4}, {Numerator: 7, Denominator: 8}} {
		r, e := tailrisk.Compute(context.Background(), losses, l)
		if e != nil {
			fmt.Println(e)
			return
		}
		fmt.Printf("%d/%d VaR=%d ES=%s/%s T=%s B=%s\n", l.Numerator, l.Denominator, r.VaR, r.ESNumerator, r.ESDenominator, r.TailMass, r.BoundaryMass)
	}
	// Output:
	// 3/4 VaR=5 ES=26/3 T=12 B=0
	// 7/8 VaR=10 ES=10/1 T=12 B=12
}
