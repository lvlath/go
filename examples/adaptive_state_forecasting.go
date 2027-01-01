//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-04: fixed-coefficient versus adaptive scalar state forecasts on a
// scheduled factor/response stream. Volatility evidence is a separate target:
// predicted variance over a window is not a smoothed realized variance.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/econometrics/gjrgarch"
	"github.com/lvlath/go/econometrics/kalman"
	"github.com/lvlath/go/econometrics/rv"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/ml/ols"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/series"
)

const n = 192
const step int64 = 1_000_000_000

func near(a, b float64) bool {
	return math.Abs(a-b) <= 1e-10*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}
func run(ctx context.Context) error {
	times := make([]int64, n)
	x, y := make([]float64, n), make([]float64, n)
	feed := make([]asof.Observation, n)
	queries := make([]asof.Query, n)
	observations := make([]walkforward.Observation, n)
	for i := range times {
		t := int64(i+1) * step
		times[i] = t
		x[i] = .004*math.Sin(float64(i)*.37) + .002*math.Cos(float64(i)*.19)
		beta := 1.2
		if i >= 104 {
			beta = .35
		}
		y[i] = beta*x[i] + .001*math.Sin(float64(i)*1.13)
		delay := int64(0)
		if i%29 == 0 {
			delay = step / 2
		}
		feed[i] = asof.Observation{EventNS: t, AvailableNS: t + delay, Revision: 1, Valid: i%23 != 0}
		queries[i] = asof.Query{DecisionNS: t}
	}
	if _, e := series.Validate(times, y, series.GridOptions{CadenceNS: step}); e != nil {
		return e
	}
	a, e := asof.Join(ctx, feed, queries, asof.Options{MaxAgeNS: 0, MaxObservations: n, MaxQueries: n})
	if e != nil {
		return e
	}
	for i, t := range times {
		ready := a.Matches[i].Status == asof.Ready
		observations[i] = walkforward.Observation{Issue: t, HorizonEnd: t + step, Key: uint64(i + 1), FeaturesReady: ready, LabelReady: i%31 != 0}
		if ready {
			observations[i].FeaturesAt = t
		}
		if observations[i].LabelReady {
			observations[i].LabelAt = t + step
		}
	}
	w := walkforward.Window{Start: step, TrainEnd: 65 * step, CalibrationStart: 65 * step, CalibrationEnd: 97 * step, TestStart: 97 * step, TestEnd: 193 * step, MaxRows: n}
	split, e := walkforward.Split(ctx, observations, w)
	if e != nil {
		return e
	}
	var trainX, trainY []float64
	for i, r := range split.Rows {
		if r.Role == walkforward.Train && r.CanScore {
			trainX = append(trainX, x[i])
			trainY = append(trainY, y[i])
		}
	}
	design, e := matrix.NewZeros(len(trainX), 1)
	if e != nil {
		return e
	}
	for i, v := range trainX {
		if e = design.Set(i, 0, v); e != nil {
			return e
		}
	}
	fit, e := ols.FitThroughOrigin(ctx, design, trainY)
	if e != nil {
		return e
	}
	b, intercept := fit.Model.Coefficients()
	if len(b) != 1 || intercept != 0 {
		return fmt.Errorf("OLS coefficients")
	}
	var cross, square, targetSquare float64
	var res []float64
	for i, v := range trainX {
		cross += v * trainY[i]
		square += v * v
		targetSquare += trainY[i] * trainY[i]
		res = append(res, trainY[i]-v*b[0])
	}
	if !near(b[0], cross/square) {
		return fmt.Errorf("OLS normal-equation oracle")
	}
	m, e := stats.SummarizePopulation(res)
	if e != nil {
		return e
	}
	fmt.Printf("train=%d fixed_beta=%.6f residual_mean=%.8f residual_variance=%.9f\n", len(trainX), b[0], m.Mean, m.Variance)
	state, e := kalman.StartScalar(ctx, 64, b[0], .04)
	if e != nil {
		return e
	}
	mean, varp := b[0], .04
	var score, varianceScore []pairedloss.Row
	realized := make([]rv.Observation, n)
	volModel, e := gjrgarch.New(gjrgarch.Parameters{Omega: 1e-7, Alpha: .06, Gamma: .06, Beta: .84})
	if e != nil {
		return e
	}
	initial, e := volModel.UnconditionalVariance()
	if e != nil {
		return e
	}
	var vs gjrgarch.State
	have := false
	variancePred := make([]float64, n)
	varianceValid := make([]bool, n)
	for i, row := range observations {
		// Predictions are made from the prior state before this interval's label
		// arrives; all updates occur at the following issue boundary. Missing
		// observations advance the state without fabricating a measurement.
		v := split.Rows[i]
		admitted := row.FeaturesReady && row.LabelReady
		// The fitted coefficient becomes available at TrainEnd. Never replay it as a pre-training forecast.
		if i >= 64 {
			priorMean, priorVar := mean, varp+.0004
			f := kalman.ScalarFrame{Index: int64(i + 1), F: 1, NoiseFactor: .02, H: x[i], R: 1e-6, Z: y[i], Valid: admitted}
			r, er := kalman.StepScalar(ctx, state, f)
			if er != nil {
				return er
			}
			p, er := r.Prior()
			if er != nil {
				return er
			}
			ps, er := p.Snapshot()
			if er != nil {
				return er
			}
			if !near(ps.Mean[0], priorMean) || !near(ps.Covariance[0], priorVar) {
				return fmt.Errorf("prior %d", i)
			}
			mean, varp = priorMean, priorVar
			if admitted {
				k := priorVar * x[i] / (x[i]*x[i]*priorVar + 1e-6)
				mean += k * (y[i] - x[i]*mean)
				varp = (1-k*x[i])*(1-k*x[i])*priorVar + k*k*1e-6
			}
			state, er = r.Posterior()
			if er != nil {
				return er
			}
			post, er := state.Snapshot()
			if er != nil {
				return er
			}
			if !near(post.Mean[0], mean) || !near(post.Covariance[0], varp) {
				return fmt.Errorf("posterior %d", i)
			}
			if v.Role == walkforward.Test {
				score = append(score, pairedloss.Row{Actual: y[i], Model: x[i] * ps.Mean[0], Baseline: x[i] * b[0], ActualValid: v.CanScore, ModelValid: v.CanIssue, BaselineValid: v.CanIssue})
				if i%16 == 0 {
					fmt.Printf("issue=%d ready=%t prior=%.6f posterior=%.6f covariance=%.8f\n", i, v.CanIssue, ps.Mean[0], post.Mean[0], post.Covariance[0])
				}
			}
		}
		// Fixed-grid return observations. The target is an observed log increment,
		// not an arithmetic return or an estimate of the latent state.
		realized[i] = rv.Observation{EndNS: times[i] + step, LogReturn: y[i], Valid: row.LabelReady}
		var er error
		if have {
			variancePred[i], er = volModel.ForecastNextVariance(vs)
			if er != nil {
				return er
			}
			varianceValid[i] = true
		}
		if v.Role == walkforward.Test {
			varianceScore = append(varianceScore, pairedloss.Row{Actual: y[i] * y[i], Model: variancePred[i], Baseline: targetSquare / float64(len(trainY)), ActualValid: row.LabelReady && row.LabelAt <= w.TestEnd, ModelValid: varianceValid[i], BaselineValid: varianceValid[i]})
		}
		if !row.LabelReady {
			have = false
			continue
		}
		if have {
			vs, er = volModel.Step(vs, y[i])
		} else {
			vs, er = volModel.InitialState(y[i], initial)
		}
		if er != nil {
			return er
		}
		have = true
	}
	r, e := pairedloss.ScoreRows(ctx, score)
	if e != nil {
		return e
	}
	if !r.LossDefined {
		return fmt.Errorf("no paired forecasts")
	}
	fmt.Printf("state_forecasts scheduled=%d paired=%d candidate=%.8f baseline=%.8f gain=%.8f\n", r.Scheduled, r.PairedCount, r.ModelMAE, r.BaseMAE, r.Gain)
	vr, e := rv.Compute(ctx, realized, rv.Options{CadenceNS: step, Window: 8})
	if e != nil {
		return e
	}
	count := 0
	for i, p := range vr.Points {
		if p.Status != rv.Ready {
			continue
		}
		var s, bv float64
		for j := i - 7; j <= i; j++ {
			s += y[j] * y[j]
			if j > i-7 {
				bv += math.Abs(y[j] * y[j-1])
			}
		}
		if !near(p.Variance, s) || !near(p.Bipower, math.Pi/2*bv) {
			return fmt.Errorf("RV oracle %d", i)
		}
		count++
	}
	// Compare single-interval conditional variance with the same interval's
	// squared observed increment, never with an eight-interval sum.
	vscore, e := pairedloss.ScoreRows(ctx, varianceScore)
	if e != nil {
		return e
	}
	if count == 0 || !vscore.LossDefined {
		return fmt.Errorf("variance cohort empty")
	}
	fmt.Printf("RV complete windows=%d; single-interval variance scheduled=%d paired=%d MAE=%.9f baseline=%.9f gain=%.9f\n", count, vscore.Scheduled, vscore.PairedCount, vscore.ModelMAE, vscore.BaseMAE, vscore.Gain)
	return nil
}
func main() {
	if e := run(context.Background()); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
	fmt.Println("PASS adaptive_state_forecasting")

	// Output:
	// train=57 fixed_beta=1.208312 residual_mean=-0.00003494 residual_variance=0.000000497
	// issue=96 ready=true prior=1.218985 posterior=1.205688 covariance=0.00788458
	// issue=112 ready=true prior=0.817854 posterior=0.752353 covariance=0.00682273
	// issue=128 ready=true prior=0.459263 posterior=0.459521 covariance=0.00748773
	// issue=144 ready=true prior=0.436499 posterior=0.439575 covariance=0.00801662
	// issue=160 ready=true prior=0.388226 posterior=0.369997 covariance=0.00564359
	// issue=176 ready=true prior=0.364857 posterior=0.350760 covariance=0.00774854
	// state_forecasts scheduled=96 paired=86 candidate=0.00087145 baseline=0.00233281 gain=0.00146135
	// RV complete windows=138; single-interval variance scheduled=96 paired=90 MAE=0.000002146 baseline=0.000014197 gain=0.000012051
	// PASS adaptive_state_forecasting
}
