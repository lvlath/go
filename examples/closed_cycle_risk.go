//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package main audits distinct closed-cycle and complete-period risk cohorts.
// This standalone example preserves chronological capital and exact signed units.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/drawdown"
	"github.com/lvlath/go/evaluation/profitfactor"
	"github.com/lvlath/go/evaluation/tailrisk"
)

const (
	initialCapital            = int64(10_000_000) // Engineered account in micro-USDT.
	exactBinary64IntegerLimit = int64(1 << 53)
	cutoff                    = "2026-12-26T00:00:00Z" // Synthetic report cut, not a market observation.
)

// prepare converts each settled PnL exactly and preserves capital order.
// The adapter rejects sign and capital overflow before changing the domain.
func prepare(pnl []int64) ([]int64, []int64, []float64, error) {
	losses := make([]int64, len(pnl))
	capital := make([]int64, len(pnl)+1)
	equity := make([]float64, len(capital))
	capital[0], equity[0] = initialCapital, float64(initialCapital)
	for i, p := range pnl {
		if p == math.MinInt64 {
			return nil, nil, nil, fmt.Errorf("cycle %d: PnL-to-loss overflow", i)
		}
		losses[i] = -p
		// Use a wide sum before admitting the next float64 equity mark.
		next := new(big.Int).Add(big.NewInt(capital[i]), big.NewInt(p))
		if !next.IsInt64() || next.Sign() < 0 || next.Cmp(big.NewInt(exactBinary64IntegerLimit)) > 0 {
			return nil, nil, nil, fmt.Errorf("cycle %d: capital outside exact nonnegative integer equity domain", i)
		}
		capital[i+1] = next.Int64()
		equity[i+1] = float64(capital[i+1])
	}
	return losses, capital, equity, nil
}

// auditProfit checks exact ledger totals and the dimensionless realized ratio.
func auditProfit(pnl []int64, r *profitfactor.Result) error {
	var profit, loss, term big.Int
	wins, losses, flat := 0, 0, 0
	for _, p := range pnl {
		switch {
		case p > 0:
			profit.Add(&profit, term.SetInt64(p))
			wins++
		case p < 0:
			loss.Sub(&loss, term.SetInt64(p))
			losses++
		default:
			flat++
		}
	}
	if r == nil || loss.Sign() <= 0 || !r.Valid || r.Reason != "" || r.Wins != wins || r.Losses != losses || r.Flat != flat || r.GrossProfitUnits != profit.String() || r.GrossLossUnits != loss.String() {
		return fmt.Errorf("closed-cycle profit-factor evidence mismatch")
	}
	want, _ := new(big.Rat).SetFrac(&profit, &loss).Float64()
	if math.Float64bits(r.Value) != math.Float64bits(want) {
		return fmt.Errorf("closed-cycle profit-factor ratio mismatch")
	}
	return nil
}

// auditTail independently expands the small scenario denominator into subunits.
// The selected tail copies determine both mass witnesses and exact ES.
func auditTail(losses []int64, r tailrisk.Result, level tailrisk.Level) error {
	if !r.Defined || r.Level != level || r.N != len(losses) {
		return fmt.Errorf("tail report admission mismatch")
	}
	var expanded []int64
	for _, v := range losses {
		for j := uint32(0); j < level.Denominator; j++ {
			expanded = append(expanded, v)
		}
	}
	slices.Sort(expanded)
	start := len(losses) * int(level.Numerator)
	v := expanded[start-1]
	worse, tied, boundary := 0, 0, 0
	for _, x := range losses {
		if x > v {
			worse++
		} else if x == v {
			tied++
		}
	}
	var sum, term big.Int
	for _, x := range expanded[start:] {
		sum.Add(&sum, term.SetInt64(x))
		if x == v {
			boundary++
		}
	}
	tail := len(expanded) - start
	exact := new(big.Rat).SetFrac(&sum, big.NewInt(int64(tail)))
	want, _ := exact.Float64()
	if r.Rank != (start-1)/int(level.Denominator)+1 || r.VaR != v || r.StrictlyWorse != worse || r.Tied != tied || r.TailMass != fmt.Sprint(tail) || r.BoundaryMass != fmt.Sprint(boundary) || r.ESNumerator != exact.Num().String() || r.ESDenominator != exact.Denom().String() || math.Float64bits(r.ES) != math.Float64bits(want) {
		return fmt.Errorf("tail report exact evidence mismatch")
	}
	return nil
}

// auditDepth uses exact rational ratios on the chronological integer capital.
// It independently selects the first exact maximum and first recovery.
func auditDepth(capital []int64, r *drawdown.Result) error {
	if r == nil || len(r.Depth) != len(capital) {
		return fmt.Errorf("drawdown shape mismatch")
	}
	peak, bestPeak, trough, recovery := 0, 0, 0, 0
	var maximum big.Rat
	for i, value := range capital {
		if value > capital[peak] {
			peak = i
		}
		depth := big.NewRat(capital[peak]-value, capital[peak])
		want, _ := depth.Float64()
		if math.Float64bits(r.Depth[i]) != math.Float64bits(want) {
			return fmt.Errorf("drawdown depth mismatch at %d", i)
		}
		if depth.Cmp(&maximum) > 0 {
			maximum.Set(depth)
			bestPeak, trough = peak, i
		}
	}
	if trough != 0 {
		recovery = -1
		for i := trough + 1; i < len(capital); i++ {
			if capital[i] >= capital[bestPeak] {
				recovery = i
				break
			}
		}
	}
	want, _ := maximum.Float64()
	if r.PeakIndex != bestPeak || r.TroughIndex != trough || r.RecoveryIndex != recovery || math.Float64bits(r.Maximum) != math.Float64bits(want) {
		return fmt.Errorf("drawdown witness mismatch")
	}
	return nil
}

// run admits two separate engineered cohorts; no real trades or private logs.
func run(ctx context.Context) error {
	// One realized net PnL per settled cycle, chronological closure order.
	pnl := []int64{120000, 90000, -40000, 180000, 0, 110000, -60000, 70000, 90000, -900000, -300000, 80000}
	losses, capital, equity, err := prepare(pnl)
	if err != nil {
		return err
	}
	before := slices.Clone(losses)
	pf, err := profitfactor.Compute(ctx, pnl)
	if err != nil {
		return err
	}
	level := tailrisk.Level{Numerator: 7, Denominator: 8}
	tail, err := tailrisk.Compute(ctx, losses, level)
	if err != nil {
		return err
	}
	dd, err := drawdown.Compute(ctx, equity)
	if err != nil {
		return err
	}
	if !slices.Equal(losses, before) {
		return fmt.Errorf("tailrisk changed chronology")
	}
	if err = auditProfit(pnl, pf); err != nil {
		return err
	}
	if err = auditTail(losses, tail, level); err != nil {
		return err
	}
	if err = auditDepth(capital, dd); err != nil {
		return err
	}
	// A second, separate complete-period cohort includes marked open positions
	// by its engineered accounting definition. It is not pooled with cycles.
	periodLosses := []int64{-200000, 100000, 0, -100000, 250000, 0, 50000, -300000, 100000, 400000, 0, -50000}
	periodLevel := tailrisk.Level{Numerator: 3, Denominator: 4}
	period, err := tailrisk.Compute(ctx, periodLosses, periodLevel)
	if err != nil {
		return err
	}
	if err = auditTail(periodLosses, period, periodLevel); err != nil {
		return err
	}
	fmt.Printf("source=engineered cutoff=%s unit=micro-USDT unresolved_cycles=0\n", cutoff)
	fmt.Printf("closed-cycle PnL=%v\n", pnl)
	fmt.Printf("signed losses=%v\n", losses)
	fmt.Printf("chronological capital=%v\n", capital)
	fmt.Printf("PF=%.6f profit=%s loss=%s wins=%d losses=%d flat=%d\n", pf.Value, pf.GrossProfitUnits, pf.GrossLossUnits, pf.Wins, pf.Losses, pf.Flat)
	fmt.Printf("closed-cycle N=%d alpha=%d/%d rank=%d VaR=%d ES=%s/%s tail=%s/%d boundary=%s/%d worse=%d ties=%d\n", tail.N, tail.Level.Numerator, tail.Level.Denominator, tail.Rank, tail.VaR, tail.ESNumerator, tail.ESDenominator, tail.TailMass, tail.Level.Denominator, tail.BoundaryMass, tail.Level.Denominator, tail.StrictlyWorse, tail.Tied)
	fmt.Printf("drawdown=%.6f peak=%d trough=%d recovery=%d\n", dd.Maximum, dd.PeakIndex, dd.TroughIndex, dd.RecoveryIndex)
	fmt.Printf("full-period N=%d alpha=%d/%d VaR=%d ES=%s/%s tail=%s/%d boundary=%s/%d\n", period.N, period.Level.Numerator, period.Level.Denominator, period.VaR, period.ESNumerator, period.ESDenominator, period.TailMass, period.Level.Denominator, period.BoundaryMass, period.Level.Denominator)
	fmt.Println("PASS: independent ledger, atomic tail and chronological depth witnesses")
	return nil
}

func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// source=engineered cutoff=2026-12-26T00:00:00Z unit=micro-USDT unresolved_cycles=0
// closed-cycle PnL=[120000 90000 -40000 180000 0 110000 -60000 70000 90000 -900000 -300000 80000]
// signed losses=[-120000 -90000 40000 -180000 0 -110000 60000 -70000 -90000 900000 300000 -80000]
// chronological capital=[10000000 10120000 10210000 10170000 10350000 10350000 10460000 10400000 10470000 10560000 9660000 9360000 9440000]
// PF=0.569231 profit=740000 loss=1300000 wins=7 losses=4 flat=1
// closed-cycle N=12 alpha=7/8 rank=11 VaR=300000 ES=700000/1 tail=12/8 boundary=4/8 worse=1 ties=1
// drawdown=0.113636 peak=9 trough=11 recovery=-1
// full-period N=12 alpha=3/4 VaR=100000 ES=250000/1 tail=12/4 boundary=4/4
// PASS: independent ledger, atomic tail and chronological depth witnesses
