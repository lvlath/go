//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Causal beta audit: compare a dynamic zero-intercept exposure with a frozen
// through-origin OLS fit on the same matured XRP/BTC residual cohort.
// Run from the module root: go run examples/causal_beta.go
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/econometrics/kalman"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/ml/ols"
	"github.com/lvlath/go/numeric/matrix"
)

const (
	trainingRows    = 12
	regimeBoundary  = 24
	basisPoint      = 1e-4
	processSD       = .08
	measurementSD   = 4 * basisPoint
	initialVariance = .09
	turnoverCostBP  = 2.0
	profileID       = "beta-rw-v1-q0.0064-r1.6e-7"
	oracleTolerance = 2e-14
)

// sample is one engineered hourly pair in basis points, available together.
// An unavailable pair retains the scheduled index but does not update beta.
type sample struct {
	btc, xrp float64
	valid    bool
}

// data preserves chronological order, with a predefined regime change and
// two engineered outages. These are synthetic measurements, not exchange logs.
var data = []sample{
	{18, 24, true}, {-24, -31, true}, {31, 39, true}, {-16, -20, true}, {9, 14, true}, {27, 35, true},
	{-35, -43, true}, {22, 28, true}, {16, 21, true}, {-28, -34, true}, {19, 26, true}, {-12, -17, true},
	{24, 31, true}, {-22, -28, true}, {34, 44, true}, {-17, -20, true}, {0, 0, false}, {15, 19, true},
	{-29, -36, true}, {13, 15, true}, {27, 35, true}, {-23, -29, true}, {20, 24, true}, {-30, -37, true},
	{14, 11, true}, {-30, -22, true}, {25, 20, true}, {-19, -14, true}, {33, 26, true}, {0, 0, false},
	{-11, -9, true}, {21, 15, true}, {-26, -18, true}, {18, 14, true}, {-32, -22, true}, {28, 20, true},
	{-16, -10, true}, {22, 17, true}, {-27, -20, true}, {11, 8, true},
}

// cohort accumulates independent squared and absolute errors on admitted rows.
// The pairedloss package separately supplies aligned absolute-loss diagnostics.
type cohort struct {
	n                                  int
	modelSS, baseSS, modelAbs, baseAbs float64
}

// add records one common matured target; it never alters an issued beta.
func (c *cohort) add(actual, model, baseline float64) {
	a, b := actual-model, actual-baseline
	c.n++
	c.modelSS += a * a
	c.baseSS += b * b
	c.modelAbs += math.Abs(a)
	c.baseAbs += math.Abs(b)
}

// report prints RMS in basis points with an explicit common denominator.
func (c cohort) report(label string) {
	if c.n == 0 {
		fmt.Printf("%s pairs=0 RMS=undefined\n", label)
		return
	}
	fmt.Printf("%s pairs=%d RMS(kalman/ols)=%.3f/%.3f bp\n", label, c.n, math.Sqrt(c.modelSS/float64(c.n))/basisPoint, math.Sqrt(c.baseSS/float64(c.n))/basisPoint)
}

// closeEnough compares moderate, independently derived reference quantities.
func closeEnough(a, b float64) bool {
	return !math.IsNaN(a) && !math.IsInf(a, 0) && math.Abs(a-b) <= oracleTolerance*math.Max(1, math.Abs(b))
}

// fitBaseline freezes an origin-constrained OLS on the training prefix alone.
// The direct scalar normal-equation identity is only an independent witness,
// never a replacement for the library's QR fitting implementation.
func fitBaseline(ctx context.Context) (float64, error) {
	x, err := matrix.NewDense(trainingRows, 1)
	if err != nil {
		return 0, err
	}
	y := make([]float64, trainingRows)
	var xy, xx float64
	for i, row := range data[:trainingRows] {
		if !row.valid {
			return 0, fmt.Errorf("invalid training row %d", i)
		}
		a, b := row.btc*basisPoint, row.xrp*basisPoint
		if err = x.Set(i, 0, a); err != nil {
			return 0, err
		}
		y[i] = b
		xy += a * b
		xx += a * a
	}
	result, err := ols.FitThroughOrigin(ctx, x, y)
	if err != nil {
		return 0, err
	}
	slopes, intercept := result.Model.Coefficients()
	if len(slopes) != 1 || intercept != 0 || !closeEnough(slopes[0], xy/xx) {
		return 0, fmt.Errorf("OLS origin witness mismatch")
	}
	return slopes[0], nil
}

// frame constructs the complete model for one scheduled interval. Parameters
// are frozen before evaluation; no observation can tune Q or R retrospectively.
func frame(i int, row sample) kalman.Frame {
	h, z := 0.0, 0.0
	if row.valid {
		h, z = row.btc*basisPoint, row.xrp*basisPoint
	}
	return kalman.Frame{Index: int64(i), F: []float64{1}, Shift: []float64{0}, NoiseFactor: []float64{processSD}, H: []float64{h}, R: []float64{measurementSD * measurementSD}, Z: []float64{z}, Valid: []bool{row.valid}}
}

// run executes a chronological fit/issue/mature/update audit with an independent
// scalar conditional-covariance recurrence and paired-loss checks. The example
// reports turnover as an exposure diagnostic; it does not simulate fills.
func run() error {
	ctx := context.Background()
	fixed, err := fitBaseline(ctx)
	if err != nil {
		return err
	}
	state, err := kalman.Start(ctx, kalman.Initial{Index: trainingRows - 1, Mean: []float64{fixed}, Covariance: []float64{initialVariance}})
	if err != nil {
		return err
	}
	// beta and variance form an independent scalar oracle for the filter path.
	beta, variance := fixed, initialVariance
	issuedBeta := fixed
	lastHedge := fixed
	previousAvailable := true
	n := len(data) - trainingRows
	actual, model, baseline := make([]float64, n), make([]float64, n), make([]float64, n)
	actualValid, decisionValid := make([]bool, n), make([]bool, n)
	var all, stable, shifted cohort
	missing, withheld := 0, 0
	turnover := 0.0
	for i := trainingRows; i < len(data); i++ {
		row := data[i]
		j := i - trainingRows
		// Maturity stage: use the already frozen beta(i-1) with BTC(i) only
		// after both current returns become available. No future BTC enters beta(i-1).
		actualValid[j] = row.valid
		decisionValid[j] = previousAvailable && row.valid
		if row.valid {
			actual[j] = row.xrp * basisPoint
		} else {
			missing++
		}
		if decisionValid[j] {
			model[j] = issuedBeta * row.btc * basisPoint
			baseline[j] = fixed * row.btc * basisPoint
			all.add(actual[j], model[j], baseline[j])
			if i < regimeBoundary {
				stable.add(actual[j], model[j], baseline[j])
			} else {
				shifted.add(actual[j], model[j], baseline[j])
			}
		} else {
			withheld++
		}
		// Assimilation stage: only now expose the synchronized current interval.
		f := frame(i, row)
		r, e := kalman.Step(ctx, state, f)
		if e != nil {
			return e
		}
		if r.Updated != row.valid {
			return fmt.Errorf("availability mismatch at %d", i)
		}
		prior, e := r.Prior()
		if e != nil {
			return e
		}
		ps, e := prior.Snapshot()
		if e != nil {
			return e
		}
		variance += processSD * processSD
		if ps.Index != int64(i) || !closeEnough(ps.Mean[0], beta) || !closeEnough(ps.Covariance[0], variance) {
			return fmt.Errorf("prior mismatch at %d", i)
		}
		if row.valid {
			h, z := f.H[0], f.Z[0]
			u := variance * h
			s := h*u + f.R[0]
			gain := u / s
			beta += gain * (z - h*beta)
			variance -= gain * u
			if !closeEnough(r.Gain[0], gain) {
				return fmt.Errorf("gain mismatch at %d", i)
			}
		}
		next, e := r.Posterior()
		if e != nil {
			return e
		}
		cp, e := next.Snapshot()
		if e != nil {
			return e
		}
		if cp.Index != int64(i) || !closeEnough(cp.Mean[0], beta) || !closeEnough(cp.Covariance[0], variance) {
			return fmt.Errorf("posterior mismatch at %d", i)
		}
		state = next
		issuedBeta = cp.Mean[0]
		previousAvailable = row.valid
		// A missing interval never authorizes a hedge decision. Count only changes
		// between available decisions, carrying the last external exposure over gaps.
		if row.valid {
			turnover += math.Abs(issuedBeta - lastHedge)
			lastHedge = issuedBeta
		}
	}
	scored, err := pairedloss.Score(ctx, actual, model, baseline, actualValid, decisionValid, decisionValid)
	if err != nil {
		return err
	}
	if !scored.LossDefined || int(scored.PairedCount) != all.n || len(scored.Paired) != n || !closeEnough(scored.ModelMAE, all.modelAbs/float64(all.n)) || !closeEnough(scored.BaseMAE, all.baseAbs/float64(all.n)) {
		return fmt.Errorf("paired-loss cohort mismatch")
	}
	for i, paired := range scored.Paired {
		if paired != decisionValid[i] {
			return fmt.Errorf("paired mask mismatch at %d", i)
		}
		if paired {
			expected := math.Abs(actual[i]-baseline[i]) - math.Abs(actual[i]-model[i])
			if !closeEnough(scored.RowDelta[i], expected) {
				return fmt.Errorf("paired loss witness mismatch at %d", i)
			}
		}
	}
	fmt.Printf("source=engineered-hourly-pairs train=%d test=%d profile=%s\n", trainingRows, n, profileID)
	fmt.Printf("fixed-beta=%.5f final-beta=%.5f missing=%d unpaired=%d\n", fixed, issuedBeta, missing, withheld)
	stable.report("stable-regime")
	shifted.report("shifted-regime")
	all.report("common-cohort")
	fmt.Printf("paired MAE(kalman/ols)=%.3f/%.3f bp\n", scored.ModelMAE/basisPoint, scored.BaseMAE/basisPoint)
	fmt.Printf("hedge-turnover(kalman/ols)=%.4f/0.0000 cost-proxy=%.3f bp\n", turnover, turnover*turnoverCostBP)
	fmt.Println("PASS causal_beta: diagnostics only; no trade authorization")
	return nil
}

// main reports any failed invariant to stderr and exits nonzero.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// source=engineered-hourly-pairs train=12 test=28 profile=beta-rw-v1-q0.0064-r1.6e-7
// fixed-beta=1.27536 final-beta=0.73117 missing=2 unpaired=4
// stable-regime pairs=10 RMS(kalman/ols)=1.029/1.056 bp
// shifted-regime pairs=14 RMS(kalman/ols)=4.241/12.931 bp
// common-cohort pairs=24 RMS(kalman/ols)=3.307/9.900 bp
// paired MAE(kalman/ols)=1.941/7.611 bp
// hedge-turnover(kalman/ols)=0.7372/0.0000 cost-proxy=1.474 bp
// PASS causal_beta: diagnostics only; no trade authorization
