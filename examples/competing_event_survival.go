//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// EX-02: competing thermal shutdown and controlled maintenance events on an
// engineered observation grid. Administrative censoring, confirmed loss,
// ambiguous and pending outcomes are not interchangeable.
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/competingrisk"
	"github.com/lvlath/go/evaluation/firstpassage"
	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/evaluation/walkforward"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/series"
)

const tick int64 = 1_000_000_000
const horizon = 6

type episode struct {
	kind        firstpassage.Outcome
	at          int
	delay       int
	probability float64
}

// Two intentionally different source strata; no assertion of population ranking.
var cohorts = [][]episode{
	{{firstpassage.TargetFirst, 1, 0, .6}, {firstpassage.StopFirst, 1, 0, .25}, {firstpassage.Censored, 2, 0, .4}, {firstpassage.TargetFirst, 2, 1, .55}, {firstpassage.StopFirst, 2, 0, .2}, {firstpassage.Censored, 3, 0, .4}, {firstpassage.TargetFirst, 3, 0, .7}, {firstpassage.StopFirst, 3, 0, .25}, {firstpassage.Timeout, 6, 0, .15}, {firstpassage.Timeout, 6, 0, .15}, {firstpassage.Ambiguous, 3, 0, .5}, {firstpassage.Pending, 4, 0, .3}},
	{{firstpassage.TargetFirst, 2, 0, .5}, {firstpassage.StopFirst, 1, 0, .4}, {firstpassage.Censored, 2, 0, .45}, {firstpassage.Ambiguous, 2, 0, .5}, {firstpassage.Ambiguous, 3, 1, .55}, {firstpassage.StopFirst, 4, 0, .4}, {firstpassage.TargetFirst, 4, 0, .6}, {firstpassage.Timeout, 6, 0, .2}, {firstpassage.Censored, 1, 0, .5}, {firstpassage.Pending, 3, 0, .45}, {firstpassage.Timeout, 6, 0, .2}, {firstpassage.TargetFirst, 6, 2, .65}},
}

func label(ctx context.Context, e episode, origin, cut int64) (firstpassage.Result, error) {
	var feed []asof.Observation
	var rows []firstpassage.Observation
	var times []int64
	var values []float64
	for j := 1; j <= horizon; j++ {
		if e.kind == firstpassage.Pending && j >= e.at {
			break
		}
		t := origin + int64(j)*tick
		known := t
		if j == e.at {
			known += int64(e.delay) * tick
		}
		if known > cut {
			break
		}
		valid := !(j == e.at && e.kind == firstpassage.Censored)
		r := firstpassage.Observation{At: t, KnownAt: known, Valid: valid}
		if valid && j == e.at {
			r.Target = e.kind == firstpassage.TargetFirst || e.kind == firstpassage.Ambiguous
			r.Stop = e.kind == firstpassage.StopFirst || e.kind == firstpassage.Ambiguous
		}
		rows = append(rows, r)
		times = append(times, t)
		values = append(values, 0)
		feed = append(feed, asof.Observation{EventNS: t, AvailableNS: known, Revision: 1, Valid: valid})
		if !valid || r.Target || r.Stop {
			break
		}
	}
	if len(times) > 0 {
		if _, err := series.Validate(times, values, series.GridOptions{CadenceNS: tick}); err != nil {
			return firstpassage.Result{}, err
		}
	}
	// No future row is passed into FirstPassage. ASOF independently certifies the
	// observed delivery prefix at the retrospective cut, not the issue-time state.
	joined, err := asof.JoinAt(ctx, feed, cut, asof.Options{MaxAgeNS: cut - origin, MaxObservations: horizon, MaxQueries: 1})
	if err != nil {
		return firstpassage.Result{}, err
	}
	wantIndex := len(rows) - 1
	wantStatus := asof.Missing
	if wantIndex >= 0 {
		wantStatus = asof.Ready
		if !rows[wantIndex].Valid {
			wantStatus = asof.Invalid
		}
	}
	if joined.Consumed != len(rows) || joined.Matches[0].Index != wantIndex || joined.Matches[0].Status != wantStatus {
		return firstpassage.Result{}, fmt.Errorf("delivery prefix")
	}
	return firstpassage.Evaluate(ctx, rows, firstpassage.Window{Origin: origin, End: origin + horizon*tick, Step: tick, AsOf: cut})
}

// Rational independent Aalen-Johansen oracle, retaining tied events/censors.
func curve(ctx context.Context, name string, subjects []competingrisk.Subject) error {
	r, err := competingrisk.Estimate(ctx, subjects, len(subjects))
	if err != nil {
		return err
	}
	s, f1, f2 := big.NewRat(1, 1), new(big.Rat), new(big.Rat)
	risk := len(subjects)
	times := make([]int64, 0, len(subjects))
	for _, x := range subjects {
		times = append(times, x.Duration)
	}
	slices.Sort(times)
	times = slices.Compact(times)
	if len(r.Points) != len(times) || r.Initial != risk {
		return fmt.Errorf("curve shape")
	}
	fmt.Printf("%s subjects=%d\n", name, risk)
	for i, t := range times {
		d1, d2, c := 0, 0, 0
		for _, x := range subjects {
			if x.Duration == t {
				switch x.Cause {
				case competingrisk.First:
					d1++
				case competingrisk.Second:
					d2++
				case competingrisk.Censor:
					c++
				}
			}
		}
		old := new(big.Rat).Set(s)
		f1.Add(f1, new(big.Rat).Mul(old, big.NewRat(int64(d1), int64(risk))))
		f2.Add(f2, new(big.Rat).Mul(old, big.NewRat(int64(d2), int64(risk))))
		s.Mul(old, big.NewRat(int64(risk-d1-d2), int64(risk)))
		p := r.Points[i]
		a, _ := s.Float64()
		b, _ := f1.Float64()
		d, _ := f2.Float64()
		if p.Time != t || p.AtRisk != risk || p.FirstCount != d1 || p.SecondCount != d2 || p.Censored != c || math.Abs(p.Survival-a) > 2e-14 || math.Abs(p.FirstCIF-b) > 2e-14 || math.Abs(p.SecondCIF-d) > 2e-14 {
			return fmt.Errorf("AJ witness at %d", t)
		}
		fmt.Printf("  tick=%d risk=%d events=%d/%d censor=%d S=%.6f CIF=%.6f/%.6f\n", t, risk, d1, d2, c, p.Survival, p.FirstCIF, p.SecondCIF)
		risk -= d1 + d2 + c
	}
	return nil
}
func run(ctx context.Context) error {
	// A completed episode may be discovered only after the evaluation cutoff.
	origin := int64(10) * tick
	lateEvent := episode{firstpassage.TargetFirst, 2, 2, .6}
	early, err := label(ctx, lateEvent, origin, origin+3*tick)
	if err != nil {
		return err
	}
	late, err := label(ctx, lateEvent, origin, origin+8*tick)
	if err != nil {
		return err
	}
	if early.LabelValid || early.Outcome != firstpassage.Pending || !late.LabelValid || late.KnownAt != origin+4*tick {
		return fmt.Errorf("late event maturity")
	}
	// Even an early decisive outcome cannot shorten the fixed risk window.
	w0 := walkforward.Window{Start: 0, TrainEnd: origin, CalibrationStart: origin, CalibrationEnd: origin + 5*tick, TestStart: origin + 5*tick, TestEnd: origin + 20*tick, MaxRows: 1}
	o0 := walkforward.Observation{Issue: origin, HorizonEnd: origin + horizon*tick + 1, FeaturesReady: true, FeaturesAt: origin, LabelReady: true, LabelAt: late.KnownAt}
	s0, err := walkforward.Split(ctx, []walkforward.Observation{o0}, w0)
	if err != nil {
		return err
	}
	if !s0.Rows[0].CanIssue || s0.Rows[0].CanScore {
		return fmt.Errorf("fixed risk overlap not purged")
	}
	fmt.Printf("delayed target early=%d mature=%d fixed-risk score=%t\n", early.Outcome, late.Outcome, s0.Rows[0].CanScore)
	for k, source := range cohorts {
		var obs []walkforward.Observation
		var results []firstpassage.Result
		var base, ambFirst, ambSecond []competingrisk.Subject
		var counts [7]int
		for i, e := range source {
			origin := int64(10+i*10) * tick
			cut := origin + 8*tick
			r, err := label(ctx, e, origin, cut)
			if err != nil {
				return err
			}
			if r.Outcome != e.kind {
				return fmt.Errorf("episode %d outcome=%d want=%d", i, r.Outcome, e.kind)
			}
			counts[r.Outcome]++
			results = append(results, r)
			o := walkforward.Observation{Issue: origin, Key: uint64(i), HorizonEnd: origin + horizon*tick + 1, FeaturesReady: true, FeaturesAt: origin, LabelReady: r.LabelValid}
			if r.LabelValid {
				o.LabelAt = r.KnownAt
			}
			obs = append(obs, o)
			// Duration is a normalized tick. Censored row itself is not event-free.
			subject := competingrisk.Subject{}
			switch r.Outcome {
			case firstpassage.TargetFirst:
				subject = competingrisk.Subject{Duration: (r.At - origin) / tick, Cause: competingrisk.First}
			case firstpassage.StopFirst:
				subject = competingrisk.Subject{Duration: (r.At - origin) / tick, Cause: competingrisk.Second}
			case firstpassage.Timeout:
				subject = competingrisk.Subject{Duration: horizon, Cause: competingrisk.Censor}
			case firstpassage.Censored:
				subject = competingrisk.Subject{Duration: int64(r.Confirmed), Cause: competingrisk.Censor}
			case firstpassage.Ambiguous:
				ambFirst = append(ambFirst, competingrisk.Subject{Duration: (r.At - origin) / tick, Cause: competingrisk.First})
				ambSecond = append(ambSecond, competingrisk.Subject{Duration: (r.At - origin) / tick, Cause: competingrisk.Second})
				continue
			case firstpassage.Pending:
				continue
			default:
				return fmt.Errorf("unknown outcome")
			}
			base = append(base, subject)
		}
		w := walkforward.Window{Start: 0, TrainEnd: tick, CalibrationStart: tick, CalibrationEnd: 2 * tick, TestStart: 2 * tick, TestEnd: 140 * tick, MaxRows: len(obs)}
		split, err := walkforward.Split(ctx, obs, w)
		if err != nil {
			return err
		}
		var scores []forecastscore.BinaryRow
		for i, a := range split.Rows {
			scores = append(scores, forecastscore.BinaryRow{Model: source[i].probability, Baseline: .4, Event: results[i].TargetWon, ModelValid: a.CanIssue, BaselineValid: a.CanIssue, EventValid: a.CanScore})
		}
		r, err := forecastscore.ScoreBinary(ctx, scores, 5)
		if err != nil {
			return err
		}
		if r.Paired != counts[firstpassage.TargetFirst]+counts[firstpassage.StopFirst]+counts[firstpassage.Timeout] {
			return fmt.Errorf("binary cohort")
		}
		fmt.Printf("source=%d planned=%d outcomes=%v paired=%d brier=%.6f unknown-target-rate=%d/%d..%d/%d\n", k, len(source), counts[1:], r.Paired, r.Model.Brier, counts[firstpassage.TargetFirst], len(source), counts[firstpassage.TargetFirst]+counts[firstpassage.Ambiguous]+counts[firstpassage.Pending]+counts[firstpassage.Censored], len(source))
		if err = curve(ctx, "base", base); err != nil {
			return err
		}
		if err = curve(ctx, "ambiguous-as-first", append(slices.Clone(base), ambFirst...)); err != nil {
			return err
		}
		if err = curve(ctx, "ambiguous-as-second", append(slices.Clone(base), ambSecond...)); err != nil {
			return err
		}
	}
	return nil
}
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("PASS competing_event_survival")

	// Output:
	// delayed target early=6 mature=1 fixed-risk score=false
	// source=0 planned=12 outcomes=[3 3 2 1 2 1] paired=8 brier=0.082812 unknown-target-rate=3/12..7/12
	// base subjects=10
	//   tick=1 risk=10 events=1/1 censor=1 S=0.800000 CIF=0.100000/0.100000
	//   tick=2 risk=7 events=1/1 censor=1 S=0.571429 CIF=0.214286/0.214286
	//   tick=3 risk=4 events=1/1 censor=0 S=0.285714 CIF=0.357143/0.357143
	//   tick=6 risk=2 events=0/0 censor=2 S=0.285714 CIF=0.357143/0.357143
	// ambiguous-as-first subjects=11
	//   tick=1 risk=11 events=1/1 censor=1 S=0.818182 CIF=0.090909/0.090909
	//   tick=2 risk=8 events=1/1 censor=1 S=0.613636 CIF=0.193182/0.193182
	//   tick=3 risk=5 events=2/1 censor=0 S=0.245455 CIF=0.438636/0.315909
	//   tick=6 risk=2 events=0/0 censor=2 S=0.245455 CIF=0.438636/0.315909
	// ambiguous-as-second subjects=11
	//   tick=1 risk=11 events=1/1 censor=1 S=0.818182 CIF=0.090909/0.090909
	//   tick=2 risk=8 events=1/1 censor=1 S=0.613636 CIF=0.193182/0.193182
	//   tick=3 risk=5 events=1/2 censor=0 S=0.245455 CIF=0.315909/0.438636
	//   tick=6 risk=2 events=0/0 censor=2 S=0.245455 CIF=0.315909/0.438636
	// source=1 planned=12 outcomes=[3 2 2 2 2 1] paired=7 brier=0.133214 unknown-target-rate=3/12..8/12
	// base subjects=9
	//   tick=0 risk=9 events=0/0 censor=1 S=1.000000 CIF=0.000000/0.000000
	//   tick=1 risk=8 events=0/1 censor=1 S=0.875000 CIF=0.000000/0.125000
	//   tick=2 risk=6 events=1/0 censor=0 S=0.729167 CIF=0.145833/0.125000
	//   tick=4 risk=5 events=1/1 censor=0 S=0.437500 CIF=0.291667/0.270833
	//   tick=6 risk=3 events=1/0 censor=2 S=0.291667 CIF=0.437500/0.270833
	// ambiguous-as-first subjects=11
	//   tick=0 risk=11 events=0/0 censor=1 S=1.000000 CIF=0.000000/0.000000
	//   tick=1 risk=10 events=0/1 censor=1 S=0.900000 CIF=0.000000/0.100000
	//   tick=2 risk=8 events=2/0 censor=0 S=0.675000 CIF=0.225000/0.100000
	//   tick=3 risk=6 events=1/0 censor=0 S=0.562500 CIF=0.337500/0.100000
	//   tick=4 risk=5 events=1/1 censor=0 S=0.337500 CIF=0.450000/0.212500
	//   tick=6 risk=3 events=1/0 censor=2 S=0.225000 CIF=0.562500/0.212500
	// ambiguous-as-second subjects=11
	//   tick=0 risk=11 events=0/0 censor=1 S=1.000000 CIF=0.000000/0.000000
	//   tick=1 risk=10 events=0/1 censor=1 S=0.900000 CIF=0.000000/0.100000
	//   tick=2 risk=8 events=1/1 censor=0 S=0.675000 CIF=0.112500/0.212500
	//   tick=3 risk=6 events=0/1 censor=0 S=0.562500 CIF=0.112500/0.325000
	//   tick=4 risk=5 events=1/1 censor=0 S=0.337500 CIF=0.225000/0.437500
	//   tick=6 risk=3 events=1/0 censor=2 S=0.225000 CIF=0.337500/0.437500
	// PASS competing_event_survival
}
