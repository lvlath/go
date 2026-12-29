//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This standalone research scenario joins series, rv and pairedloss on a
// synthetic twelve-hour price feed. It preserves outages and label maturity.
// All prices are engineered, not historical market observations or a fitted strategy.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"time"

	"github.com/lvlath/go/econometrics/rv"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/timeseries/series"
)

const (
	cadenceNS         = int64(5 * time.Minute)
	window            = 12
	trainingHours     = 3
	missingPrice      = 62
	unavailableSuffix = 6
	initialPriceCents = 10_000
	centsPerUnit      = 100
)

// priceFixture constructs a reproducible closed-price tape from engineered
// integer-cent changes. The first three hours are quiet; subsequent hours
// contain ordinary movement, a source outage, a single shock and choppy returns.
// Availability is immediate at close for observed prices in this fixture only.
// Complexity: O(n) time and storage, one coordinate for every scheduled close.
func priceFixture() ([]int64, []float64, []bool) {
	changes := []int{
		4, -3, 2, -5, 3, -2, 4, -1, 2, -3, 4, -2,
		3, -4, 2, -3, 4, -2, 3, -4, 2, -1, 3, -2,
		2, -5, 4, -3, 2, -4, 3, -2, 5, -3, 2, -4,
		9, -7, 12, -8, 10, -6, 8, -9, 11, -7, 9, -6,
		12, -8, 10, -6, 15, -11, 9, -8, 12, -7, 10, -9,
		14, -10, 12, -9, 10, -8, 11, -9, 13, -10, 12, -7,
		5, -3, 4, -2, 240, -4, 3, -2, 5, -4, 2, -3,
		6, -5, 7, -4, 6, -3, 5, -4, 6, -3, 4, -2,
		32, -31, 35, -34, 33, -32, 36, -35, 31, -30, 34, -33,
		29, -27, 30, -28, 31, -29, 28, -26, 32, -30, 29, -28,
		8, -6, 7, -5, 6, -4, 5, -3, 8, -5, 7, -4,
		4, -3, 5, -2, 4, -3, 5, -4, 3, -2, 4, -3,
	}
	n := len(changes) + 1
	times, prices, valid := make([]int64, n), make([]float64, n), make([]bool, n)
	price := initialPriceCents
	for i := range times {
		if i > 0 {
			price += changes[i-1]
		}
		times[i] = int64(i) * cadenceNS
		prices[i] = float64(price) / centsPerUnit
		valid[i] = i != missingPrice
	}
	// Deliberately unusable payload: the adapter must never pass it to LogReturns.
	prices[missingPrice] = math.NaN()
	return times, prices, valid
}

// prepareReturns validates each contiguous admitted price run with series and
// maps its adjacent log returns back to the full scheduled return grid.
// The missing price removes BOTH affected intervals, without compressing time.
// Complexity: O(n) time and output; no cross-gap pairs or reconstructed prices.
func prepareReturns(times []int64, prices []float64, present []bool) ([]rv.Observation, error) {
	if len(times) != len(prices) || len(times) != len(present) || len(times) < 2 {
		return nil, fmt.Errorf("inconsistent price fixture shape")
	}
	rows := make([]rv.Observation, len(times)-1)
	for i := range rows {
		rows[i].EndNS = times[i+1]
	}
	for start := 0; start < len(prices); {
		if !present[start] {
			start++
			continue
		}
		end := start + 1
		for end < len(prices) && present[end] {
			end++
		}
		if _, err := series.Validate(times[start:end], prices[start:end], series.GridOptions{CadenceNS: cadenceNS}); err != nil {
			return nil, fmt.Errorf("price segment [%d,%d): %w", start, end, err)
		}
		returns, err := series.LogReturns(prices[start:end])
		if err != nil {
			return nil, fmt.Errorf("price returns [%d,%d): %w", start, end, err)
		}
		if len(returns.Values) != end-start || len(returns.Valid) != end-start || returns.Valid[0] {
			return nil, fmt.Errorf("unexpected return transform shape at %d", start)
		}
		for j := 1; j < end-start; j++ {
			// Local j closes at global price start+j and return index start+j-1.
			rows[start+j-1].LogReturn = returns.Values[j]
			rows[start+j-1].Valid = returns.Valid[j]
		}
		start = end
	}
	return rows, nil
}

// referenceVariance rebuilds a declared inclusive window independently from
// the supplied return coordinates. It rounds the exact rational sum once.
// Complexity: O(W) bounded-width arithmetic; deliberately not a rolling kernel.
func referenceVariance(rows []rv.Observation, first, last int) (float64, bool) {
	if first < 0 || last >= len(rows) || first > last {
		return 0, false
	}
	var total, x, square big.Rat
	for j := first; j <= last; j++ {
		if !rows[j].Valid || (j > first && rows[j].Reset) {
			return 0, false
		}
		x.SetFloat64(rows[j].LogReturn)
		square.Mul(&x, &x)
		total.Add(&total, &square)
	}
	value, _ := total.Float64()
	return value, true
}

// verifyScore independently reconstructs the three-way cohort and exact
// absolute-loss summaries. It never derives Gain from rounded MAEs.
// Complexity: O(n) rational operations; all result masks are checked by index.
func verifyScore(score pairedloss.Result, actual, model, base []float64, av, mv, bv []bool) error {
	var modelSum, baseSum, a, m, b, modelLoss, baseLoss, delta big.Rat
	actualCount, modelCount, baseCount, pairs := 0, 0, 0, 0
	if len(score.Paired) != len(actual) || len(score.RowDelta) != len(actual) {
		return fmt.Errorf("score trace shape")
	}
	for i := range actual {
		if av[i] {
			actualCount++
		}
		if mv[i] {
			modelCount++
		}
		if bv[i] {
			baseCount++
		}
		paired := av[i] && mv[i] && bv[i]
		if score.Paired[i] != paired {
			return fmt.Errorf("score mask mismatch at %d", i)
		}
		if !paired {
			if math.Float64bits(score.RowDelta[i]) != 0 {
				return fmt.Errorf("unpaired numeric trace at %d", i)
			}
			continue
		}
		pairs++
		a.SetFloat64(actual[i])
		m.SetFloat64(model[i])
		b.SetFloat64(base[i])
		modelLoss.Sub(&a, &m)
		modelLoss.Abs(&modelLoss)
		baseLoss.Sub(&a, &b)
		baseLoss.Abs(&baseLoss)
		modelSum.Add(&modelSum, &modelLoss)
		baseSum.Add(&baseSum, &baseLoss)
		delta.Sub(&baseLoss, &modelLoss)
		want, _ := delta.Float64()
		if want == 0 {
			want = 0
		}
		if math.Float64bits(score.RowDelta[i]) != math.Float64bits(want) {
			return fmt.Errorf("row delta at %d", i)
		}
	}
	if score.Scheduled != uint64(len(actual)) || score.ActualCount != uint64(actualCount) || score.ModelCount != uint64(modelCount) || score.BaselineCount != uint64(baseCount) || score.PairedCount != uint64(pairs) || pairs == 0 || !score.LossDefined || !score.CoverageDefined {
		return fmt.Errorf("invalid or insufficient common cohort")
	}
	den := big.NewRat(int64(pairs), 1)
	modelMean, _ := new(big.Rat).Quo(&modelSum, den).Float64()
	baseMean, _ := new(big.Rat).Quo(&baseSum, den).Float64()
	gain, _ := new(big.Rat).Quo(new(big.Rat).Sub(&baseSum, &modelSum), den).Float64()
	coverage, _ := big.NewRat(int64(pairs), int64(actualCount)).Float64()
	if score.ModelMAE != modelMean || score.BaseMAE != baseMean || score.Gain != gain || score.Coverage != coverage {
		return fmt.Errorf("exact summary mismatch")
	}
	return nil
}

// run separates feature issue from target maturity, freezes a training-only
// baseline, audits prefix invariance, and compares two forecasts on one cohort.
// The demonstration does not establish forecast skill on independent market data.
func run() error {
	ctx := context.Background()
	times, prices, present := priceFixture()
	// Exclude future prices before any transformation, not merely before scoring.
	// This prevents full-input validation of the suffix from affecting issuance.
	priceCut := len(prices) - unavailableSuffix
	admitted, err := prepareReturns(times[:priceCut], prices[:priceCut], present[:priceCut])
	if err != nil {
		return err
	}
	if admitted[missingPrice-1].Valid || admitted[missingPrice].Valid {
		return fmt.Errorf("missing price fabricated adjacency")
	}
	cutoff := len(admitted) - 1
	opts := rv.Options{CadenceNS: cadenceNS, Window: window}
	past, err := rv.Compute(ctx, admitted, opts)
	if err != nil {
		return err
	}
	ready, gaps := 0, 0
	for i, point := range past.Points {
		want, valid := referenceVariance(admitted, i-window+1, i)
		if (point.Status == rv.Ready) != valid || (valid && point.Variance != want) {
			return fmt.Errorf("independent ready/variance mismatch at %d", i)
		}
		if point.Status == rv.Ready {
			ready++
		}
		if point.Status == rv.Gap {
			gaps++
		}
	}
	if gaps != 2 {
		return fmt.Errorf("expected exactly two lost returns, got %d", gaps)
	}
	// Three disjoint completed hourly variances from the training prefix form
	// a fixed baseline. There is no fitting or target access after its freeze.
	trainingEnd := trainingHours*window - 1
	baseline := 0.0
	for i := window - 1; i <= trainingEnd; i += window {
		point := past.Points[i]
		if point.Status != rv.Ready {
			return fmt.Errorf("training history incomplete at %d", i)
		}
		baseline += point.Variance
	}
	baseline /= trainingHours
	// At the end of the training hour the fixed baseline and trailing feature
	// are both observable. Decisions keep all coordinates through the cutoff.
	n := cutoff - trainingEnd + 1
	actual, model, base := make([]float64, n), make([]float64, n), make([]float64, n)
	av, mv, bv := make([]bool, n), make([]bool, n), make([]bool, n)
	for k := range model {
		i := trainingEnd + k
		base[k], bv[k] = baseline, true
		if point := past.Points[i]; point.Status == rv.Ready {
			model[k], mv[k] = point.Variance, true
		}
	}
	// Targets are joined only after forecasts are frozen. The target ending
	// i+W covers returns i+1,...,i+W, disjoint from the feature at i.
	for k := range actual {
		i := trainingEnd + k
		end := i + window
		if end > cutoff {
			continue
		}
		want, valid := referenceVariance(admitted, i+1, end)
		point := past.Points[end]
		if valid != (point.Status == rv.Ready) || (valid && point.Variance != want) {
			return fmt.Errorf("target alignment at decision %d", i)
		}
		if valid {
			actual[k], av[k] = point.Variance, true
		}
	}
	score, err := pairedloss.Score(ctx, actual, model, base, av, mv, bv)
	if err != nil {
		return err
	}
	if err = verifyScore(score, actual, model, base, av, mv, bv); err != nil {
		return err
	}
	// The full grid is prepared only for a retrospective invariance audit,
	// after all forecasts and loss summaries have been computed independently.
	rows, err := prepareReturns(times, prices, present)
	if err != nil {
		return err
	}
	full, err := rv.Compute(ctx, rows, opts)
	if err != nil {
		return err
	}
	for i, point := range past.Points {
		if point != full.Points[i] {
			return fmt.Errorf("future suffix changed row %d", i)
		}
	}
	fmt.Printf("prices=%d returns=%d cutoff=%d gaps=%d ready=%d\n", len(prices), len(rows), cutoff, gaps, ready)
	fmt.Printf("training_hours=%d freeze_row=%d baseline_variance=%.9f\n", trainingHours, trainingEnd, baseline)
	fmt.Printf("decisions=%d model_ready=%d matured=%d paired=%d coverage=%.3f\n", score.Scheduled, score.ModelCount, score.ActualCount, score.PairedCount, score.Coverage)
	fmt.Printf("persistence_mae=%.9f baseline_mae=%.9f gain=%.9f\n", score.ModelMAE, score.BaseMAE, score.Gain)
	fmt.Println("PASS realized_regime (synthetic research only)")
	return nil
}

// main reports an integration failure as a nonzero exit, not a silent result.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// prices=145 returns=144 cutoff=137 gaps=2 ready=114
// training_hours=3 freeze_row=35 baseline_variance=0.000001196
// decisions=103 model_ready=90 matured=78 paired=66 coverage=0.846
// persistence_mae=0.000153571 baseline_mae=0.000058597 gain=-0.000094974
// PASS realized_regime (synthetic research only)
