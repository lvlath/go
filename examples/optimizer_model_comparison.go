// go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-06: a matched ridge objective is solved analytically by the public ridge
// kernel and iteratively by L-BFGS. A separate binary model is fitted on the
// same admitted training cohort and scored against a frozen prevalence.
package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/ml/logistic"
	"github.com/lvlath/go/ml/ridge"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/optim/lbfgs"
)

const lambda = .2

func objective(x [][2]float64, y []float64) lbfgs.Objective {
	return func(ctx context.Context, w, g []float64) (float64, error) {
		if e := ctx.Err(); e != nil {
			return 0, e
		}
		clear(g)
		s := 0.
		for i, r := range x {
			d := r[0]*w[0] + r[1]*w[1] - y[i]
			s += d * d
			g[0] += d * r[0]
			g[1] += d * r[1]
		}
		for j := range w {
			g[j] = g[j]/float64(len(y)) + lambda*w[j]
		}
		return s/(2*float64(len(y))) + lambda*(w[0]*w[0]+w[1]*w[1])/2, nil
	}
}
func run(ctx context.Context) error {
	const n = 120
	x := make([][2]float64, n)
	y := make([]float64, n)
	obs := make([]walkforward.Observation, n)
	for i := range x {
		a := math.Sin(float64(i) * .31)
		b := math.Cos(float64(i) * .47)
		x[i] = [2]float64{a, b}
		y[i] = .7*a - .3*b + .15*math.Sin(float64(i)*1.93)
		t := int64(i + 1)
		obs[i] = walkforward.Observation{Issue: t, HorizonEnd: t + 1, Key: uint64(i + 1), FeaturesReady: true, FeaturesAt: t, LabelReady: true, LabelAt: t + 1}
	}
	split, e := walkforward.Split(ctx, obs, walkforward.Window{Start: 1, TrainEnd: 61, CalibrationStart: 61, CalibrationEnd: 81, TestStart: 81, TestEnd: 121, MaxRows: n})
	if e != nil {
		return e
	}
	var tx [][2]float64
	var ty, flat []float64
	var labels []uint8
	var positives int
	for i, a := range split.Rows {
		if a.Role == walkforward.Train && a.CanScore {
			tx = append(tx, x[i])
			ty = append(ty, y[i])
			flat = append(flat, x[i][:]...)
			v := uint8(0)
			if y[i] > 0 {
				v = 1
				positives++
			}
			labels = append(labels, v)
		}
	}
	m, e := matrix.NewZeros(len(tx), 2)
	if e != nil {
		return e
	}
	for i, r := range tx {
		for j, v := range r {
			if e = m.Set(i, j, v); e != nil {
				return e
			}
		}
	}
	ridgeFit, e := ridge.FitThroughOrigin(ctx, m, ty, lambda)
	if e != nil {
		return e
	}
	rw, b := ridgeFit.Model.Coefficients()
	if b != 0 {
		return fmt.Errorf("unexpected intercept")
	}
	fn := objective(tx, ty)
	plan := lbfgs.Plan{History: 5, MaxIterations: 300, MaxEvaluations: 3000, MaxTrials: 40, GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 16}
	opt, e := lbfgs.Minimize(ctx, []float64{0, 0}, fn, plan)
	if e != nil {
		return e
	}
	ow, e := opt.Point()
	if e != nil {
		return e
	}
	g := make([]float64, 2)
	ro, e := fn(ctx, rw, g)
	if e != nil {
		return e
	}
	value, e := fn(ctx, ow, g)
	if e != nil {
		return e
	}
	if math.Abs(value-opt.Value) > 1e-10 || math.Max(math.Abs(g[0]), math.Abs(g[1])) > 1e-8 {
		return fmt.Errorf("optimizer stationarity witness")
	}
	if _, e = fn(ctx, rw, g); e != nil {
		return e
	}
	if math.Abs(ro-opt.Value) > 1e-10 || math.Max(math.Abs(g[0]), math.Abs(g[1])) > 1e-8 {
		return fmt.Errorf("matched objective")
	}
	// Independent 2x2 normal-equation oracle with ridge shift n*lambda.
	a, c, d, u, v := 0., 0., 0., 0., 0.
	for i, r := range tx {
		a += r[0] * r[0]
		c += r[0] * r[1]
		d += r[1] * r[1]
		u += r[0] * ty[i]
		v += r[1] * ty[i]
	}
	a += float64(len(tx)) * lambda
	d += float64(len(tx)) * lambda
	det := a*d - c*c
	want := [2]float64{(d*u - c*v) / det, (a*v - c*u) / det}
	for i := range want {
		if math.Abs(rw[i]-want[i]) > 1e-8 || math.Abs(ow[i]-want[i]) > 1e-6 {
			return fmt.Errorf("coefficient oracle %d", i)
		}
	}
	s, e := stats.SummarizePopulation(ty)
	if e != nil {
		return e
	}
	fmt.Printf("train=%d mean=%.8f variance=%.8f ridge=%v lbfgs=%v objective=%.10f iterations=%d evaluations=%d gradient_inf=%.3g\n", len(tx), s.Mean, s.Variance, rw, ow, opt.Value, opt.Iterations, opt.Evaluations, opt.GradientInf)
	// A completed optimization is not sufficient to publish a model on a failed
	// budget. Tighten the explicit budget and check nil on failure.
	limited := plan
	limited.MaxIterations = 1
	limited.MaxEvaluations = 2
	limited.GradInfTol = 1e-15
	failed, er := lbfgs.Minimize(ctx, []float64{10, -10}, fn, limited)
	if failed != nil || !(errors.Is(er, lbfgs.ErrIterations) || errors.Is(er, lbfgs.ErrEvaluations)) {
		return fmt.Errorf("budget must not publish incumbent")
	}
	model, e := logistic.Fit(ctx, logistic.Data{Rows: len(tx), Cols: 2, X: flat, Y: labels}, logistic.Plan{L2: .1, BalancedPriorMass: 2})
	if e != nil {
		return e
	}
	prior := float64(positives) / float64(len(tx))
	var rows []forecastscore.BinaryRow
	for i, a := range split.Rows {
		if a.Role != walkforward.Test {
			continue
		}
		var p float64
		if a.CanIssue {
			var err error
			p, err = model.Model.PredictProbability(ctx, x[i][:])
			if err != nil {
				return err
			}
		}
		rows = append(rows, forecastscore.BinaryRow{Model: p, Baseline: prior, Event: y[i] > 0, ModelValid: a.CanIssue, BaselineValid: a.CanIssue, EventValid: a.CanScore})
	}
	r, e := forecastscore.ScoreBinary(ctx, rows, 8)
	if e != nil {
		return e
	}
	if !r.Defined {
		return fmt.Errorf("binary cohort")
	}
	fmt.Printf("test=%d paired=%d prior=%.6f logit_objective=%.8f brier=%.8f baseline=%.8f gain=%.8f\n", r.Rows, r.Paired, prior, model.Objective, r.Model.Brier, r.Baseline.Brier, r.Gain)
	return nil
}
func main() {
	if e := run(context.Background()); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
	fmt.Println("PASS optimizer_model_comparison")

	// Output:
	// train=60 mean=-0.00205298 variance=0.33947959 ridge=[0.509371600343832 -0.23658436035735822] lbfgs=[0.5093716001878625 -0.2365843603150703] objective=0.0483336837 iterations=5 evaluations=6 gradient_inf=1.14e-10
	// test=40 paired=40 prior=0.500000 logit_objective=0.47846298 brier=0.09345514 baseline=0.25000000 gain=0.15654486
	// PASS optimizer_model_comparison
}
