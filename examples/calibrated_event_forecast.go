//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-01: chronological thermal-protection probability audit. The deterministic
// fixture is engineered, not plant data. Each episode occupies a disjoint
// ten-second slot; a delayed source or unknown outcome remains on that grid.
// Fit and calibration use distinct matured cohorts; test outcomes never fit.
// Run explicitly from a matching module checkout.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/firstpassage"
	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/evaluation/pairedloss"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/ml/gbdt"
	"github.com/lvlath/go/ml/isotonic"
	"github.com/lvlath/go/ml/logistic"
	"github.com/lvlath/go/timeseries/acf"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/series"
)

const (
	count         = 1440
	sec     int64 = 1_000_000_000
	cadence       = 10 * sec
	cols          = 3
	bins          = 10
)

type dataset struct {
	x            [][cols]float64
	obs          []walkforward.Observation
	events       []firstpassage.Result
	status       []asof.Status
	readinessACF float64
}

// mix is a fixed integer fixture generator, not a statistical RNG or a model.
func mix(i int) float64 {
	v := uint64(i+1) * 0x9e3779b97f4a7c15
	v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9
	v = (v ^ (v >> 27)) * 0x94d049bb133111eb
	return float64((v^(v>>31))>>11) / 9007199254740992
}

func makeData(ctx context.Context) (dataset, error) {
	d := dataset{x: make([][cols]float64, count), obs: make([]walkforward.Observation, count), events: make([]firstpassage.Result, count), status: make([]asof.Status, count)}
	queries := make([]asof.Query, count)
	times := make([]int64, count)
	load := make([]float64, count)
	var feed []asof.Observation
	var temperature []float64
	// Both feed slices retain delivery order, including invalid revisions.
	for i := range queries {
		t := int64(i+1) * cadence
		times[i] = t
		queries[i] = asof.Query{DecisionNS: t}
		load[i] = 2*mix(3*i) - 1
		if i%23 == 0 {
			continue
		}
		delay := int64(0)
		if i%17 == 0 {
			delay = sec
		}
		temp := 2*mix(3*i+1) - 1
		feed = append(feed, asof.Observation{EventNS: t, AvailableNS: t + delay, Revision: 1, Valid: i%31 != 0})
		temperature = append(temperature, temp)
		if i%37 == 0 {
			feed = append(feed, asof.Observation{EventNS: t, AvailableNS: t + 2*sec, Revision: 2, Valid: true})
			temperature = append(temperature, temp+.125)
		}
	}
	if _, err := series.Validate(times, load, series.GridOptions{CadenceNS: cadence}); err != nil {
		return d, err
	}
	joined, err := asof.Join(ctx, feed, queries, asof.Options{MaxAgeNS: 0, MaxObservations: len(feed), MaxQueries: count})
	if err != nil {
		return d, err
	}
	ready := make([]float64, count)
	// A deliberately quadratic independent winner oracle checks all original
	// delivery indices. No valid earlier revision may bypass an invalid winner.
	for i, q := range queries {
		winner := -1
		for j, r := range feed {
			if r.AvailableNS > q.DecisionNS {
				break
			}
			if winner < 0 || r.EventNS > feed[winner].EventNS || (r.EventNS == feed[winner].EventNS && (r.Revision > feed[winner].Revision || r.Revision == feed[winner].Revision && r.AvailableNS > feed[winner].AvailableNS)) {
				winner = j
			}
		}
		want := asof.Missing
		if winner >= 0 {
			want = asof.Ready
			if !feed[winner].Valid {
				want = asof.Invalid
			} else if feed[winner].EventNS != q.DecisionNS {
				want = asof.Stale
			}
		}
		m := joined.Matches[i]
		if m.Index != winner || m.Status != want {
			return d, fmt.Errorf("source winner at %d", i)
		}
		d.status[i] = m.Status
		if m.Status == asof.Ready {
			ready[i] = 1
			d.x[i][0] = load[i]
			d.x[i][1] = temperature[m.Index]
		}
	}
	corr, err := acf.ComputeDefault(ready, 1)
	if err != nil {
		return d, err
	}
	d.readinessACF = corr.Values[1]
	// Differences use contiguous admitted runs, never a compacted ready-only list.
	for a := 0; a < count; {
		if ready[a] == 0 {
			a++
			continue
		}
		b := a + 1
		for b < count && ready[b] == 1 {
			b++
		}
		if b-a >= 2 {
			v := make([]float64, b-a)
			for j := range v {
				v[j] = d.x[a+j][1]
			}
			dr, e := series.Difference(v, 1)
			if e != nil {
				return d, e
			}
			for j := 1; j < len(v); j++ {
				if !dr.Valid[j] || math.Abs(dr.Values[j]-(v[j]-v[j-1])) > 1e-14 {
					return d, fmt.Errorf("difference at %d", a+j)
				}
				d.x[a+j][2] = dr.Values[j]
				d.obs[a+j].FeaturesReady = true
			}
		}
		a = b
	}
	for i, t := range times {
		// Physical response law is separate from the observed source mask. A nonlinear
		// interaction changes in the final regime; neither model is promised to win.
		u, v := load[i], 2*mix(3*i+1)-1
		z := .8*u - .5*v + 1.5*u*v
		if i >= 1080 {
			z = -.6*u + .5*v - .9*u*v
		}
		p := 1 / (1 + math.Exp(-z))
		target := mix(3*i+2) < p
		path := []firstpassage.Observation{{At: t + sec, KnownAt: t + sec, Valid: true}, {At: t + 2*sec, KnownAt: t + 2*sec, Valid: true}, {At: t + 3*sec, KnownAt: t + 3*sec, Valid: true}}
		switch {
		case i%41 == 0:
			path[0].Valid = false
		case i%43 == 0:
			path = path[:1]
		case i%47 == 0:
			path[1].Target = true
			path[1].Stop = true
		case i%11 == 0: // timeout, no event
		default:
			path[1].Target = target
			path[1].Stop = !target
			if i%19 == 0 {
				path[1].KnownAt = t + 8*sec
			}
		}
		outcome, e := firstpassage.Evaluate(ctx, path, firstpassage.Window{Origin: t, End: t + 3*sec, Step: sec, AsOf: times[count-1] + cadence})
		if e != nil {
			return d, e
		}
		d.events[i] = outcome
		o := &d.obs[i]
		o.Issue = t
		o.Key = uint64(i)
		o.HorizonEnd = t + 3*sec + 1
		if o.FeaturesReady {
			o.FeaturesAt = t
		}
		o.LabelReady = outcome.LabelValid
		if o.LabelReady {
			o.LabelAt = outcome.KnownAt
		}
	}
	return d, nil
}

var window = walkforward.Window{Start: cadence, TrainEnd: 721 * cadence, CalibrationStart: 723 * cadence, CalibrationEnd: 1081 * cadence, TestStart: 1083 * cadence, TestEnd: (count + 1) * cadence, MaxRows: count}

type fitted struct {
	log                *logistic.FitResult
	tree               *gbdt.FitResult
	cal                [2]*isotonic.FitResult
	prior              float64
	train, calibration int
}

func probability(ctx context.Context, f fitted, x [cols]float64) ([2]float64, error) {
	a, e := f.log.Model.PredictProbability(ctx, x[:])
	if e != nil {
		return [2]float64{}, e
	}
	b, e := f.tree.Model.PredictProbability(ctx, x[:])
	return [2]float64{a, b}, e
}
func fit(ctx context.Context, d dataset, split walkforward.Result) (fitted, error) {
	var f fitted
	var x []float64
	var y []uint8
	positives := 0
	for i, a := range split.Rows {
		if a.Role != walkforward.Train || !a.CanScore {
			continue
		}
		x = append(x, d.x[i][:]...)
		v := uint8(0)
		if d.events[i].TargetWon {
			v = 1
			positives++
		}
		y = append(y, v)
	}
	f.train = len(y)
	if positives == 0 || positives == len(y) {
		return f, fmt.Errorf("degenerate train cohort")
	}
	f.prior = float64(positives) / float64(len(y))
	var err error
	f.log, err = logistic.Fit(ctx, logistic.Data{Rows: len(y), Cols: cols, X: x, Y: y}, logistic.Plan{L2: .1, BalancedPriorMass: 2})
	if err != nil {
		return f, err
	}
	f.tree, err = gbdt.Fit(ctx, gbdt.Data{Rows: len(y), Cols: cols, X: x, Y: y}, gbdt.Plan{Rounds: 16, Depth: 2, Bins: 16, MinLeaf: 8, LearnRate: .2, Lambda: 1, MinGain: 0, MaxCells: 10000, MaxNodes: 1024})
	if err != nil {
		return f, err
	}
	var cal [2][]isotonic.Observation
	for i, a := range split.Rows {
		if a.Role != walkforward.Calibration || !a.CanScore {
			continue
		}
		p, e := probability(ctx, f, d.x[i])
		if e != nil {
			return f, e
		}
		label := uint8(0)
		if d.events[i].TargetWon {
			label = 1
		}
		for j := range cal {
			cal[j] = append(cal[j], isotonic.Observation{Score: p[j], Label: label, Count: 1})
		}
	}
	f.calibration = len(cal[0])
	for j := range cal {
		f.cal[j], err = isotonic.Fit(ctx, cal[j])
		if err != nil {
			return f, err
		}
		blocks, e := f.cal[j].Blocks()
		if e != nil {
			return f, e
		}
		var total uint64
		for k, b := range blocks {
			total += b.Total
			if b.Positives > b.Total || b.Total == 0 || k > 0 && blocks[k-1].Positives*b.Total >= b.Positives*blocks[k-1].Total {
				return f, fmt.Errorf("invalid PAVA partition")
			}
		}
		if total != uint64(f.calibration) {
			return f, fmt.Errorf("PAVA count")
		}
	}
	return f, nil
}

// Direct exact Brier oracle: the library rounds Brier and Gain independently.
func exactScores(rows []forecastscore.BinaryRow) (int, float64, float64, float64) {
	n := 0
	m, b := new(big.Rat), new(big.Rat)
	for _, r := range rows {
		if !r.ModelValid || !r.BaselineValid || !r.EventValid {
			continue
		}
		n++
		y := int64(0)
		if r.Event {
			y = 1
		}
		for j, p := range []float64{r.Model, r.Baseline} {
			v := new(big.Rat).Sub(new(big.Rat).SetFloat64(p), big.NewRat(y, 1))
			v.Mul(v, v)
			if j == 0 {
				m.Add(m, v)
			} else {
				b.Add(b, v)
			}
		}
	}
	if n == 0 {
		return 0, 0, 0, 0
	}
	den := big.NewRat(int64(n), 1)
	m.Quo(m, den)
	b.Quo(b, den)
	gain := new(big.Rat).Sub(b, m)
	mf, _ := m.Float64()
	bf, _ := b.Float64()
	gf, _ := gain.Float64()
	return n, mf, bf, gf
}
func equalFit(a, b fitted) error {
	ca, e := a.log.Model.Coefficients()
	if e != nil {
		return e
	}
	cb, e := b.log.Model.Coefficients()
	if e != nil {
		return e
	}
	if !slices.Equal(ca, cb) || a.prior != b.prior || a.train != b.train || a.calibration != b.calibration || a.tree.Model.RoundCount() != b.tree.Model.RoundCount() {
		return fmt.Errorf("future altered fit")
	}
	for r := 0; r < a.tree.Model.RoundCount(); r++ {
		n, ok := a.tree.Model.NodeCount(r)
		m, ok2 := b.tree.Model.NodeCount(r)
		if !ok || !ok2 || n != m {
			return fmt.Errorf("tree shape")
		}
		for k := 0; k < n; k++ {
			x, ok := a.tree.Model.Node(r, k)
			y, ok2 := b.tree.Model.Node(r, k)
			if !ok || !ok2 || x != y {
				return fmt.Errorf("future altered node")
			}
		}
	}
	for j := range a.cal {
		x, e := a.cal[j].Blocks()
		if e != nil {
			return e
		}
		y, e := b.cal[j].Blocks()
		if e != nil {
			return e
		}
		if !slices.Equal(x, y) {
			return fmt.Errorf("future altered calibration")
		}
	}
	return nil
}
func run(ctx context.Context) error {
	d, err := makeData(ctx)
	if err != nil {
		return err
	}
	issue := slices.Clone(d.obs)
	for i := range issue {
		issue[i].LabelReady = false
		issue[i].LabelAt = 0
	}
	early, err := walkforward.Split(ctx, issue, window)
	if err != nil {
		return err
	}
	late, err := walkforward.Split(ctx, d.obs, window)
	if err != nil {
		return err
	}
	var outcomes [7]int
	var status [5]int
	for i, a := range late.Rows {
		if early.Rows[i].Role != a.Role || early.Rows[i].CanIssue != a.CanIssue {
			return fmt.Errorf("label changed issue")
		}
		outcomes[d.events[i].Outcome]++
		status[d.status[i]]++
	}
	f, err := fit(ctx, d, late)
	if err != nil {
		return err
	}
	// Change every test payload and label, then independently refit on the same
	// earlier admission. Model/threshold/plateau comparisons are exact.
	revised := d
	revised.x = slices.Clone(d.x)
	revised.events = slices.Clone(d.events)
	revised.obs = slices.Clone(d.obs)
	for i, a := range late.Rows {
		if a.Role == walkforward.Test {
			revised.x[i][0] += 7
			revised.events[i].TargetWon = !revised.events[i].TargetWon
			revised.obs[i].LabelReady = false
			revised.obs[i].LabelAt = 0
		}
	}
	changed, err := walkforward.Split(ctx, revised.obs, window)
	if err != nil {
		return err
	}
	for i, a := range changed.Rows {
		if a.Role != early.Rows[i].Role || a.CanIssue != early.Rows[i].CanIssue {
			return fmt.Errorf("future revision altered admission at %d", i)
		}
	}
	check, err := fit(ctx, revised, changed)
	if err != nil {
		return err
	}
	if err = equalFit(f, check); err != nil {
		return err
	}
	fmt.Printf("engineered episodes=%d status missing/invalid/stale/ready=%v readiness-acf1=%.6f\n", count, status[1:], d.readinessACF)
	fmt.Printf("outcomes target/stop/timeout/ambiguous/censored/pending=%v\n", outcomes[1:])
	fmt.Printf("train=%d calibration=%d prior=%.6f logistic objective=%.8f gradient=%.3g iterations=%d trees=%d loss-last=%.8f\n", f.train, f.calibration, f.prior, f.log.Objective, f.log.GradientInf, f.log.Iterations, f.tree.Model.RoundCount(), f.tree.Loss[len(f.tree.Loss)-1])
	for j, c := range f.cal {
		b, e := c.Blocks()
		if e != nil {
			return e
		}
		fmt.Printf("calibrator=%d plateaus=%d first=%d/%d last=%d/%d\n", j, len(b), b[0].Positives, b[0].Total, b[len(b)-1].Positives, b[len(b)-1].Total)
	}
	var score [4][]forecastscore.BinaryRow
	var absolute [4][]pairedloss.Row
	var outside [2]int
	issued, mature := 0, 0
	for i, a := range late.Rows {
		if a.Role != walkforward.Test {
			continue
		}
		var p [4]float64
		if early.Rows[i].CanIssue {
			issued++
			raw, e := probability(ctx, f, d.x[i])
			if e != nil {
				return e
			}
			replayed, e := probability(ctx, check, d.x[i])
			if e != nil {
				return e
			}
			if raw != replayed {
				return fmt.Errorf("frozen prediction changed at %d", i)
			}
			p[0], p[2] = raw[0], raw[1]
			for j := 0; j < 2; j++ {
				c, e := f.cal[j].PredictLinear(raw[j], isotonic.Clamp)
				if e != nil {
					return e
				}
				p[j*2+1] = c.Probability
				if c.Outside {
					outside[j]++
				}
			}
		}
		if a.CanScore {
			mature++
		}
		y := 0.
		if d.events[i].TargetWon {
			y = 1
		}
		for j := range p {
			score[j] = append(score[j], forecastscore.BinaryRow{Model: p[j], Baseline: f.prior, Event: y == 1, ModelValid: early.Rows[i].CanIssue, BaselineValid: early.Rows[i].CanIssue, EventValid: a.CanScore})
			absolute[j] = append(absolute[j], pairedloss.Row{Actual: y, Model: p[j], Baseline: f.prior, ActualValid: a.CanScore, ModelValid: early.Rows[i].CanIssue, BaselineValid: early.Rows[i].CanIssue})
		}
	}
	fmt.Printf("test scheduled=%d issued=%d mature=%d outside=%v\n", len(score[0]), issued, mature, outside)
	for j, name := range []string{"logistic/raw", "logistic/calibrated", "gbdt/raw", "gbdt/calibrated"} {
		r, e := forecastscore.ScoreBinary(ctx, score[j], bins)
		if e != nil {
			return e
		}
		a, e := pairedloss.ScoreRows(ctx, absolute[j])
		if e != nil {
			return e
		}
		n, m, b, g := exactScores(score[j])
		if !r.Defined || r.Paired != n || n != mature || !slices.Equal(r.Included, a.Paired) || r.Model.Brier != m || r.Baseline.Brier != b || r.Gain != g {
			return fmt.Errorf("common exact score %s", name)
		}
		fmt.Printf("%s paired=%d events=%d brier=%.8f baseline=%.8f gain=%+.8f ece=%.8f mae=%.8f\n", name, n, r.Events, m, b, g, r.Model.ECE, a.ModelMAE)
		for k, x := range r.Model.Bins {
			if x.Defined {
				fmt.Printf("  bin=%d n=%d events=%d mean=%.6f observed=%.6f\n", k, x.Count, x.Events, x.Mean, x.Observed)
			}
		}
	}
	return nil
}
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("PASS calibrated_event_forecast")

	// Output:
	// engineered episodes=1440 status missing/invalid/stale/ready=[1 46 139 1254] readiness-acf1=-0.048850
	// outcomes target/stop/timeout/ambiguous/censored/pending=[621 598 122 30 36 33]
	// train=501 calibration=253 prior=0.419162 logistic objective=0.66548049 gradient=9.87e-11 iterations=9 trees=16 loss-last=0.59928228
	// calibrator=0 plateaus=6 first=0/9 last=3/3
	// calibrator=1 plateaus=10 first=0/13 last=3/4
	// test scheduled=358 issued=270 mature=252 outside=[0 0]
	// logistic/raw paired=252 events=120 brier=0.27428953 baseline=0.25268539 gain=-0.02160414 ece=0.12501932 mae=0.51297884
	//   bin=2 n=10 events=8 mean=0.287663 observed=0.800000
	//   bin=3 n=90 events=50 mean=0.356797 observed=0.555556
	//   bin=4 n=116 events=51 mean=0.444637 observed=0.439655
	//   bin=5 n=36 events=11 mean=0.525425 observed=0.305556
	// logistic/calibrated paired=252 events=120 brier=0.32519364 baseline=0.25268539 gain=-0.07250825 ece=0.20558756 mae=0.54027473
	//   bin=0 n=10 events=8 mean=0.000000 observed=0.800000
	//   bin=1 n=33 events=23 mean=0.103448 observed=0.696970
	//   bin=4 n=33 events=15 mean=0.419355 observed=0.454545
	//   bin=5 n=174 events=74 mean=0.546325 observed=0.425287
	//   bin=9 n=2 events=0 mean=1.000000 observed=0.000000
	// gbdt/raw paired=252 events=120 brier=0.30742442 baseline=0.25268539 gain=-0.05473903 ece=0.23314089 mae=0.52717233
	//   bin=1 n=27 events=20 mean=0.167036 observed=0.740741
	//   bin=2 n=40 events=24 mean=0.236675 observed=0.600000
	//   bin=3 n=33 events=18 mean=0.334459 observed=0.545455
	//   bin=4 n=73 events=25 mean=0.465709 observed=0.342466
	//   bin=5 n=53 events=19 mean=0.543948 observed=0.358491
	//   bin=6 n=25 events=14 mean=0.648530 observed=0.560000
	//   bin=7 n=1 events=0 mean=0.726354 observed=0.000000
	// gbdt/calibrated paired=252 events=120 brier=0.30996859 baseline=0.25268539 gain=-0.05728320 ece=0.23896162 mae=0.53146169
	//   bin=0 n=14 events=11 mean=0.000000 observed=0.785714
	//   bin=2 n=39 events=23 mean=0.237762 observed=0.589744
	//   bin=3 n=1 events=0 mean=0.306015 observed=0.000000
	//   bin=4 n=33 events=22 mean=0.424242 observed=0.666667
	//   bin=5 n=142 events=53 mean=0.538275 observed=0.373239
	//   bin=6 n=18 events=8 mean=0.611111 observed=0.444444
	//   bin=7 n=5 events=3 mean=0.750000 observed=0.600000
	// PASS calibrated_event_forecast
}
