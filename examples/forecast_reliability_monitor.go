//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-05: forecast reliability after distribution shift. A separately matured
// calibration cohort supplies a fixed conformal radius; interval coverage,
// paired error, probability quality and feature shift are different evidence.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/ml/conformal"
	"github.com/lvlath/go/ml/ridge"
	"github.com/lvlath/go/numeric/information"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/cusum"
	"github.com/lvlath/go/timeseries/series"
)

const n = 240
const step int64 = 1_000_000_000

func bin(x float64) int {
	if x < -.5 {
		return 0
	}
	if x < 0 {
		return 1
	}
	if x < .5 {
		return 2
	}
	return 3
}
func design(x []float64, ids []int) (*matrix.Dense, error) {
	m, e := matrix.NewZeros(len(ids), 1)
	if e != nil {
		return nil, e
	}
	for j, i := range ids {
		if e = m.Set(j, 0, x[i]); e != nil {
			return nil, e
		}
	}
	return m, nil
}
func run(ctx context.Context) error {
	x, y := make([]float64, n), make([]float64, n)
	times := make([]int64, n)
	feed := make([]asof.Observation, n)
	q := make([]asof.Query, n)
	obs := make([]walkforward.Observation, n)
	for i := range x {
		t := int64(i+1) * step
		times[i] = t
		x[i] = math.Sin(float64(i) * .37)
		if i >= 160 && i < 200 {
			x[i] += .9
		}
		slope := .8
		if i >= 200 {
			slope = -.4
		}
		y[i] = 1 + slope*x[i] + .15*math.Sin(float64(i)*1.9)
		delay := int64(0)
		if i%19 == 0 {
			delay = step / 2
		}
		feed[i] = asof.Observation{EventNS: t, AvailableNS: t + delay, Revision: 1, Valid: i%17 != 0}
		q[i] = asof.Query{DecisionNS: t}
	}
	if _, e := series.Validate(times, x, series.GridOptions{CadenceNS: step}); e != nil {
		return e
	}
	j, e := asof.Join(ctx, feed, q, asof.Options{MaxAgeNS: 0, MaxObservations: n, MaxQueries: n})
	if e != nil {
		return e
	}
	for i, t := range times {
		r := j.Matches[i].Status == asof.Ready
		obs[i] = walkforward.Observation{Issue: t, HorizonEnd: t + step, Key: uint64(i + 1), FeaturesReady: r, LabelReady: i%23 != 0}
		if r {
			obs[i].FeaturesAt = t
		}
		if obs[i].LabelReady {
			obs[i].LabelAt = t + step
		}
	}
	w := walkforward.Window{Start: step, TrainEnd: 81 * step, CalibrationStart: 81 * step, CalibrationEnd: 121 * step, TestStart: 121 * step, TestEnd: 241 * step, MaxRows: n}
	s, e := walkforward.Split(ctx, obs, w)
	if e != nil {
		return e
	}
	issue := slices.Clone(obs)
	for i := range issue {
		issue[i].LabelReady = false
		issue[i].LabelAt = 0
	}
	early, e := walkforward.Split(ctx, issue, w)
	if e != nil {
		return e
	}
	var train, cal, test, issuedIDs []int
	var ty []float64
	var positives int
	var center float64
	for i, a := range s.Rows {
		if early.Rows[i].Role != a.Role || early.Rows[i].CanIssue != a.CanIssue {
			return fmt.Errorf("issue changed by label at %d", i)
		}
		switch a.Role {
		case walkforward.Train:
			if a.CanScore {
				train = append(train, i)
				ty = append(ty, y[i])
				center += y[i]
				if y[i] > 1 {
					positives++
				}
			}
		case walkforward.Calibration:
			if a.CanScore {
				cal = append(cal, i)
			}
		case walkforward.Test:
			test = append(test, i)
			if early.Rows[i].CanIssue {
				issuedIDs = append(issuedIDs, i)
			}
		}
	}
	if len(train) == 0 || len(cal) < 9 || len(issuedIDs) == 0 {
		return fmt.Errorf("insufficient admitted fixture")
	}
	center /= float64(len(train))
	prior := float64(positives) / float64(len(train))
	m, e := design(x, train)
	if e != nil {
		return e
	}
	fit, e := ridge.FitWithLambda(ctx, m, ty, .03)
	if e != nil {
		return e
	}
	cm, e := design(x, cal)
	if e != nil {
		return e
	}
	cp, e := fit.Model.Predict(ctx, cm)
	if e != nil {
		return e
	}
	samples := make([]conformal.Example, len(cal))
	for i, k := range cal {
		samples[i] = conformal.Example{Base: conformal.Bounds{Lower: cp[i], Upper: cp[i]}, Target: y[k]}
	}
	cf, e := conformal.Fit(ctx, samples, conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 10}, MaxRows: n})
	if e != nil {
		return e
	}
	residuals := make([]float64, len(cal))
	for i, k := range cal {
		exact := new(big.Rat).Sub(new(big.Rat).SetFloat64(cp[i]), new(big.Rat).SetFloat64(y[k]))
		exact.Abs(exact)
		v, _ := exact.Float64()
		if new(big.Rat).SetFloat64(v).Cmp(exact) < 0 {
			v = math.Nextafter(v, math.Inf(1))
		}
		residuals[i] = v
	}
	slices.Sort(residuals)
	wantRank := ((len(cal)+1)*9 + 9) / 10
	if !cf.Finite || cf.Rank != wantRank || cf.Radius != residuals[wantRank-1] {
		return fmt.Errorf("calibration rank/radius oracle")
	}
	unavailable, e := conformal.Fit(ctx, samples[:3], conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 10}, MaxRows: n})
	if e != nil {
		return e
	}
	if unavailable.Finite || unavailable.Rank != 4 {
		return fmt.Errorf("finite-sample abstention")
	}
	fmt.Printf("train=%d calibration=%d test=%d rank=%d radius=%.8f abstention_rank=%d\n", len(train), len(cal), len(test), cf.Rank, cf.Radius, unavailable.Rank)
	tm, e := design(x, issuedIDs)
	if e != nil {
		return e
	}
	p, e := fit.Model.Predict(ctx, tm)
	if e != nil {
		return e
	}
	bounds := make([]conformal.Bounds, len(p))
	for i, v := range p {
		bounds[i] = conformal.Bounds{Lower: v, Upper: v}
	}
	intervals, e := conformal.Apply(ctx, cf.Model, bounds)
	if e != nil {
		return e
	}
	if !intervals.Finite || len(intervals.Intervals) != len(issuedIDs) {
		return fmt.Errorf("interval count")
	}
	refused, e := conformal.Apply(ctx, unavailable.Model, bounds)
	if e != nil {
		return e
	}
	if refused.Finite || refused.Intervals != nil || refused.Count != len(bounds) {
		return fmt.Errorf("unavailable model published bounds")
	}
	position := make(map[int]int, len(issuedIDs))
	for k, i := range issuedIDs {
		position[i] = k
	}
	baseHist, baseStatus := make([]uint64, 4), make([]uint64, 4)
	for i := 0; i < 80; i++ {
		baseStatus[int(j.Matches[i].Status)-1]++
		if obs[i].FeaturesReady {
			baseHist[bin(x[i])]++
		}
	}
	for from := 0; from < len(test); from += 40 {
		to := min(from+40, len(test))
		fh, sh := make([]uint64, 4), make([]uint64, 4)
		var loss []pairedloss.Row
		var prob []forecastscore.BinaryRow
		z := make([]float64, to-from)
		valid := make([]bool, to-from)
		covered, eligible, issued := 0, 0, 0
		var width float64
		for k := from; k < to; k++ {
			i := test[k]
			a := s.Rows[i]
			sh[int(j.Matches[i].Status)-1]++
			var prediction float64
			var b conformal.Bounds
			pos, ok := position[i]
			if ok != a.CanIssue {
				return fmt.Errorf("prediction index mismatch")
			}
			if ok {
				issued++
				fh[bin(x[i])]++
				prediction, b = p[pos], intervals.Intervals[pos]
				lo := new(big.Rat).Sub(new(big.Rat).SetFloat64(prediction), new(big.Rat).SetFloat64(cf.Radius))
				hi := new(big.Rat).Add(new(big.Rat).SetFloat64(prediction), new(big.Rat).SetFloat64(cf.Radius))
				if new(big.Rat).SetFloat64(b.Lower).Cmp(lo) > 0 || new(big.Rat).SetFloat64(b.Upper).Cmp(hi) < 0 {
					return fmt.Errorf("interval rounded inward")
				}
				width += b.Upper - b.Lower
			}
			if a.CanScore {
				eligible++
				if y[i] >= b.Lower && y[i] <= b.Upper {
					covered++
				}
				z[k-from] = math.Abs(y[i] - prediction)
				valid[k-from] = true
			}
			loss = append(loss, pairedloss.Row{Actual: y[i], Model: prediction, Baseline: center, ActualValid: a.CanScore, ModelValid: a.CanIssue, BaselineValid: a.CanIssue}) // Explicit fixed illustrative probability rule, not a trained classifier.
			pp := .25
			if prediction > 1 {
				pp = .75
			}
			prob = append(prob, forecastscore.BinaryRow{Model: pp, Baseline: prior, Event: y[i] > 1, ModelValid: a.CanIssue, BaselineValid: a.CanIssue, EventValid: a.CanScore})
		}
		f, e := information.JensenShannon(ctx, baseHist, fh, 4)
		if e != nil {
			return e
		}
		v, e := information.JensenShannon(ctx, baseStatus, sh, 4)
		if e != nil {
			return e
		}
		l, e := pairedloss.ScoreRows(ctx, loss)
		if e != nil {
			return e
		}
		b, e := forecastscore.ScoreBinary(ctx, prob, 4)
		if e != nil {
			return e
		}
		alarm, e := cusum.Analyze(ctx, z, valid, cusum.Options{Center: .15, Scale: .15, Allowance: .5, Threshold: 4})
		if e != nil {
			return e
		}
		if eligible == 0 || l.PairedCount != uint64(eligible) || b.Paired != eligible {
			return fmt.Errorf("shared scoring cohort")
		}
		fmt.Printf("window=%d scheduled=%d issued=%d paired=%d coverage=%d/%d issued-width=%.6f JS_feature=%.6f JS_availability=%.6f MAE=%.6f Brier=%.6f alarms=%d\n", from/40, to-from, issued, eligible, covered, eligible, width/float64(issued), f.Nats, v.Nats, l.ModelMAE, b.Model.Brier, len(alarm.Events))
	}
	return nil
}
func main() {
	if e := run(context.Background()); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
	fmt.Println("PASS forecast_reliability_monitor")

	// Output:
	// train=68 calibration=33 test=120 rank=31 radius=0.16985356 abstention_rank=4
	// window=0 scheduled=40 issued=36 paired=35 coverage=30/35 issued-width=0.339707 JS_feature=0.007639 JS_availability=0.004354 MAE=0.097245 Brier=0.062500 alarms=0
	// window=1 scheduled=40 issued=36 paired=34 coverage=28/34 issued-width=0.339707 JS_feature=0.152271 JS_availability=0.007736 MAE=0.102297 Brier=0.150735 alarms=0
	// window=2 scheduled=40 issued=35 paired=33 coverage=2/33 issued-width=0.339707 JS_feature=0.009129 JS_availability=0.005613 MAE=0.767131 Brier=0.517045 alarms=21
	// PASS forecast_reliability_monitor
}
