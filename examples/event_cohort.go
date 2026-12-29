//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Event cohort audit joins classified paths, chronological admission and cumulative incidence.
// Engineered examples keep candle-position, quote-position and decision-availability
// sources separate; no private exchange records, execution simulation or capital policy.
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/competingrisk"
	"github.com/lvlath/go/evaluation/firstpassage"
	"github.com/lvlath/go/evaluation/walkforward"
)

const (
	horizon     int64 = 6
	cut         int64 = 2000
	matureIssue int64 = 100
	entryDelay  int64 = 1
	regimes           = 2
	gapBins           = 3
)

// planned records one scheduled episode, not one fill or partial exit.
// Outcome and gap fields describe engineered source generation, never issue-time features.
type planned struct {
	regime   int
	outcome  firstpassage.Outcome
	tick     int64 // event tick, or last confirmed tick for a loss
	gap      int64 // count of missing ticks in the engineered full observation window
	immature bool
}

// source identifies a distinct task, clock and version; curves are never pooled across sources.
type source struct {
	name      string
	step      int64
	fromEntry bool
}

// strata retains planned counts and all observation diagnostics independently of CIF admission.
type strata struct {
	planned, immature, mature int
	counts                    [firstpassage.Pending + 1]int
	valid, expected           int64
	gaps                      [gapBins]int
	gapTicks                  [gapBins]int64
	maxGap                    int64
	base, allFirst, allSecond []competingrisk.Subject
}

// fixture constructs two regimes with different loss and ambiguity patterns.
// The last two episodes are calendar-immature despite engineered early target evidence.
func fixture(src source) []planned {
	if src.step == 1 {
		if src.fromEntry {
			// Quote position uses exclusive price witnesses, not candle-touch ambiguity.
			return []planned{
				{0, firstpassage.TargetFirst, 1, 0, false}, {0, firstpassage.TargetFirst, 3, 0, false}, {0, firstpassage.StopFirst, 2, 0, false}, {0, firstpassage.StopFirst, 4, 0, false}, {0, firstpassage.Timeout, horizon, 0, false}, {0, firstpassage.Timeout, horizon, 0, false}, {0, firstpassage.Censored, 1, 1, false}, {0, firstpassage.Pending, 2, 1, false},
				{1, firstpassage.TargetFirst, 2, 0, false}, {1, firstpassage.StopFirst, 1, 0, false}, {1, firstpassage.StopFirst, 4, 0, false}, {1, firstpassage.Timeout, horizon, 0, false}, {1, firstpassage.Censored, 0, 2, false}, {1, firstpassage.Censored, 2, 3, false}, {1, firstpassage.Pending, 1, 2, false}, {1, firstpassage.TargetFirst, 5, 0, false},
				{0, firstpassage.TargetFirst, 1, 0, true}, {1, firstpassage.TargetFirst, 1, 0, true},
			}
		}
		// Decision availability uses its own admission/terminal rejection history.
		return []planned{
			{0, firstpassage.TargetFirst, 1, 0, false}, {0, firstpassage.TargetFirst, 2, 0, false}, {0, firstpassage.TargetFirst, 3, 0, false}, {0, firstpassage.StopFirst, 1, 0, false}, {0, firstpassage.Timeout, horizon, 0, false}, {0, firstpassage.Censored, 3, 1, false}, {0, firstpassage.Pending, 2, 1, false},
			{1, firstpassage.TargetFirst, 3, 0, false}, {1, firstpassage.StopFirst, 1, 0, false}, {1, firstpassage.StopFirst, 2, 0, false}, {1, firstpassage.Timeout, horizon, 0, false}, {1, firstpassage.Censored, 0, 2, false}, {1, firstpassage.Censored, 1, 3, false}, {1, firstpassage.Pending, 2, 2, false},
			{0, firstpassage.TargetFirst, 1, 0, true}, {1, firstpassage.TargetFirst, 1, 0, true},
		}
	}
	// Candle intervals can witness both barriers without identifying their order.
	return []planned{
		{0, firstpassage.TargetFirst, 1, 0, false}, {0, firstpassage.TargetFirst, 2, 0, false}, {0, firstpassage.TargetFirst, 4, 0, false},
		{0, firstpassage.StopFirst, 3, 0, false}, {0, firstpassage.Timeout, horizon, 0, false}, {0, firstpassage.Timeout, horizon, 0, false},
		{0, firstpassage.Censored, 2, 1, false}, {0, firstpassage.Ambiguous, 3, 0, false}, {0, firstpassage.Pending, 1, 1, false},
		{1, firstpassage.TargetFirst, 2, 0, false}, {1, firstpassage.StopFirst, 3, 0, false}, {1, firstpassage.Timeout, horizon, 0, false},
		{1, firstpassage.Censored, 0, 2, false}, {1, firstpassage.Censored, 2, 3, false}, {1, firstpassage.Ambiguous, 1, 0, false},
		{1, firstpassage.Ambiguous, 2, 0, false}, {1, firstpassage.Ambiguous, 4, 0, false}, {1, firstpassage.Pending, 2, 2, false},
		{0, firstpassage.TargetFirst, 1, 0, true}, {1, firstpassage.TargetFirst, 1, 0, true},
	}
}

// makeWindow establishes origin, inclusive horizon and the independent issue coordinate.
// The source step is a bounded positive constant in this engineered dataset; check the
// exclusive endpoint explicitly before the walkforward conversion.
func makeWindow(src source, p planned) (int64, firstpassage.Window, error) {
	issue := matureIssue
	if p.immature {
		issue = cut - 2*src.step
	}
	origin := issue
	if src.fromEntry {
		origin += entryDelay
	}
	end := origin + horizon*src.step
	if end == math.MaxInt64 {
		return 0, firstpassage.Window{}, fmt.Errorf("exclusive endpoint overflow")
	}
	return issue, firstpassage.Window{Origin: origin, End: end, Step: src.step, AsOf: cut}, nil
}

// observations builds a fixed grid with a deliberate missing interval and recovered suffix.
// The suffix has a target after a lost prefix, which must never become the episode outcome.
func observations(p planned, w firstpassage.Window) ([]firstpassage.Observation, int64) {
	rows := make([]firstpassage.Observation, 0, horizon)
	var valid int64
	for tick := int64(1); tick <= horizon; tick++ {
		at := w.Origin + tick*w.Step
		if at > w.AsOf {
			break
		}
		o := firstpassage.Observation{At: at, KnownAt: at, Valid: true}
		if (p.outcome == firstpassage.Censored || p.outcome == firstpassage.Pending) && tick > p.tick && tick <= p.tick+p.gap {
			// Only the first lost tick is explicitly finalized for Censored; Pending has no row.
			if p.outcome == firstpassage.Censored && tick == p.tick+1 {
				o.Valid = false
				rows = append(rows, o)
			}
			continue
		}
		if tick == p.tick {
			o.Target = p.outcome == firstpassage.TargetFirst || p.outcome == firstpassage.Ambiguous
			o.Stop = p.outcome == firstpassage.StopFirst || p.outcome == firstpassage.Ambiguous
		}
		if p.gap > 0 && tick == p.tick+p.gap+1 {
			o.Target = true
		}
		valid++
		rows = append(rows, o)
	}
	return rows, valid
}

// record maps a mature firstpassage classification to the two sensitivity cohorts.
// The baseline excludes ambiguity explicitly; both scenarios keep the same denominator.
func (s *strata) record(r firstpassage.Result) error {
	if r.Outcome < firstpassage.TargetFirst || r.Outcome > firstpassage.Pending || r.Confirmed > uint64(horizon) {
		return fmt.Errorf("invalid prefix classification")
	}
	s.counts[r.Outcome]++
	if r.Outcome == firstpassage.Pending {
		return nil
	}
	duration := int64(r.Confirmed) // common normalized tick count, not absolute Result.At
	var cause competingrisk.Cause
	switch r.Outcome {
	case firstpassage.TargetFirst:
		cause = competingrisk.First
	case firstpassage.StopFirst:
		cause = competingrisk.Second
	case firstpassage.Timeout:
		if duration != horizon {
			return fmt.Errorf("timeout before complete horizon")
		}
		cause = competingrisk.Censor
	case firstpassage.Censored:
		if duration >= horizon {
			return fmt.Errorf("loss beyond confirmed grid")
		}
		cause = competingrisk.Censor
	case firstpassage.Ambiguous:
		if duration == 0 {
			return fmt.Errorf("ambiguous event without witness")
		}
		s.allFirst = append(s.allFirst, competingrisk.Subject{Duration: duration, Cause: competingrisk.First})
		s.allSecond = append(s.allSecond, competingrisk.Subject{Duration: duration, Cause: competingrisk.Second})
		return nil
	default:
		return fmt.Errorf("unknown outcome")
	}
	raw := competingrisk.Subject{Duration: duration, Cause: cause}
	s.base = append(s.base, raw)
	s.allFirst = append(s.allFirst, raw)
	s.allSecond = append(s.allSecond, raw)
	return nil
}

// audit prepares every scheduled episode before reading any outcome, then compares issue-only
// and retrospective walkforward masks. CIF admission uses the fixed calendar gate, not CanScore.
func audit(ctx context.Context, src source) error {
	plan := fixture(src)
	windows := make([]firstpassage.Window, len(plan))
	temporal := make([]walkforward.Observation, len(plan))
	var groups [regimes]strata
	w := walkforward.Window{Start: 0, TrainEnd: 20, CalibrationStart: 20, CalibrationEnd: 80, TestStart: 80, TestEnd: cut, MaxRows: len(plan)}
	for i, p := range plan {
		issue, window, err := makeWindow(src, p)
		if err != nil {
			return err
		}
		windows[i] = window
		temporal[i] = walkforward.Observation{Issue: issue, HorizonEnd: window.End + 1, Key: uint64(i), FeaturesReady: true, FeaturesAt: issue}
		groups[p.regime].planned++
	}
	issued, err := walkforward.Split(ctx, temporal, w)
	if err != nil {
		return err
	}
	var expectedScore []bool
	for i, p := range plan {
		s := &groups[p.regime]
		a := issued.Rows[i]
		if a.Role != walkforward.Test || !a.CanIssue {
			return fmt.Errorf("unexpected issue admission %d", i)
		}
		// Apply the fixed maximum risk window BEFORE observing early winners.
		if temporal[i].HorizonEnd > w.TestEnd {
			if a.Reason != walkforward.Overlap || !p.immature {
				return fmt.Errorf("invalid maturity gate %d", i)
			}
			// Verify the fixture has a known early event without admitting it.
			rows, _ := observations(p, windows[i])
			r, err := firstpassage.Evaluate(ctx, rows, windows[i])
			if err != nil || r.Outcome != firstpassage.TargetFirst {
				return fmt.Errorf("immature early-target fixture %d: %v", i, err)
			}
			s.immature++
			expectedScore = append(expectedScore, false)
			continue
		}
		if p.immature {
			return fmt.Errorf("immature fixture admitted")
		}
		s.mature++
		rows, valid := observations(p, windows[i])
		s.valid += valid
		s.expected += horizon
		bin := 0
		if p.gap == 1 {
			bin = 1
		}
		if p.gap >= 2 {
			bin = 2
		}
		s.gaps[bin]++
		s.gapTicks[bin] += p.gap
		s.maxGap = max(s.maxGap, p.gap)
		r, err := firstpassage.Evaluate(ctx, rows, windows[i])
		if err != nil {
			return err
		}
		if r.Outcome != p.outcome || (p.gap > 0 && r.Confirmed != uint64(p.tick)) {
			return fmt.Errorf("prefix mismatch %d: %+v", i, r)
		}
		// Prove that a recovered suffix cannot change the first missing/lost witness.
		if p.gap > 0 {
			changed := slices.Clone(rows)
			for j := range changed {
				if changed[j].At > r.At && changed[j].Valid {
					changed[j].Target = false
					changed[j].Stop = true
				}
			}
			q, err := firstpassage.Evaluate(ctx, changed, windows[i])
			if err != nil || q != r {
				return fmt.Errorf("future suffix changed prefix %d: %v", i, err)
			}
		}
		won, known, ready := r.BinaryLabel()
		if ready != (p.outcome == firstpassage.TargetFirst || p.outcome == firstpassage.StopFirst || p.outcome == firstpassage.Timeout) || (ready && won != (p.outcome == firstpassage.TargetFirst)) {
			return fmt.Errorf("binary label mismatch %d", i)
		}
		temporal[i].LabelReady, temporal[i].LabelAt = ready, known
		expectedScore = append(expectedScore, ready)
		if err := s.record(r); err != nil {
			return err
		}
	}
	final, err := walkforward.Split(ctx, temporal, w)
	if err != nil {
		return err
	}
	scored := 0
	for i, a := range final.Rows {
		if a.Role != issued.Rows[i].Role || a.CanIssue != issued.Rows[i].CanIssue || a.CanScore != expectedScore[i] {
			return fmt.Errorf("mask mismatch %d", i)
		}
		if a.CanScore {
			scored++
		}
	}
	fmt.Printf("source=%s grid=%d horizon=%d planned=%d binary-score=%d\n", src.name, src.step, horizon, len(plan), scored)
	var low, high [regimes]float64
	for i := range groups {
		a, b, err := report(ctx, i, &groups[i])
		if err != nil {
			return err
		}
		low[i], high[i] = a, b
	}
	// Rank only within one source and task, at the common supported horizon.
	reversal := (low[0]-low[1])*(high[0]-high[1]) < 0
	if reversal != (src.step == 60) {
		return fmt.Errorf("unexpected engineered sensitivity reversal")
	}
	fmt.Printf("ranking-reversal=%t deployment=HOLD\n", reversal)
	return nil
}

// report checks independent count identities and prints support and uncertainty for one regime.
// Gap groups are retrospective diagnostics; they are not causal adjustment strata.
func report(ctx context.Context, i int, s *strata) (float64, float64, error) {
	c := s.counts
	known := c[firstpassage.TargetFirst] + c[firstpassage.StopFirst] + c[firstpassage.Timeout]
	unknown := c[firstpassage.Censored] + c[firstpassage.Ambiguous] + c[firstpassage.Pending] + s.immature
	if known+unknown != s.planned || s.mature+s.immature != s.planned || len(s.base) != known+c[firstpassage.Censored] || len(s.allFirst) != s.mature-c[firstpassage.Pending] || len(s.allFirst) != len(s.allSecond) {
		return 0, 0, fmt.Errorf("registry reconciliation failed")
	}
	var points [3]competingrisk.Point
	for j, rows := range [][]competingrisk.Subject{s.base, s.allSecond, s.allFirst} {
		curve, err := competingrisk.Estimate(ctx, rows, s.planned)
		if err != nil {
			return 0, 0, err
		}
		p, ok := curve.At(horizon)
		if !ok {
			return 0, 0, fmt.Errorf("unsupported common horizon")
		}
		y, removed := curve.Initial, 0
		for _, q := range curve.Points {
			if q.AtRisk != y || math.Abs(q.Survival+q.FirstCIF+q.SecondCIF-1) > 1e-13 {
				return 0, 0, fmt.Errorf("risk or probability mismatch")
			}
			removed += q.Censored
			y -= q.FirstCount + q.SecondCount + q.Censored
		}
		if y != 0 || removed != c[firstpassage.Timeout]+c[firstpassage.Censored] {
			return 0, 0, fmt.Errorf("removal mismatch")
		}
		points[j] = p
	}
	if points[1].Survival != points[2].Survival || points[1].AtRisk != points[2].AtRisk || points[1].FirstCIF > points[2].FirstCIF {
		return 0, 0, fmt.Errorf("scenario structural mismatch")
	}
	name := "calm"
	if i == 1 {
		name = "turbulent"
	}
	fmt.Printf("  %s planned=%d mature=%d immature=%d target=%d stop=%d timeout=%d loss=%d ambiguous=%d pending=%d\n", name, s.planned, s.mature, s.immature, c[firstpassage.TargetFirst], c[firstpassage.StopFirst], c[firstpassage.Timeout], c[firstpassage.Censored], c[firstpassage.Ambiguous], c[firstpassage.Pending])
	fmt.Printf("  coverage=%d/%d gaps[0,1,2+]=%v gap-ticks=%v max-gap=%d raw-target-bounds=%d/%d..%d/%d\n", s.valid, s.expected, s.gaps, s.gapTicks, s.maxGap, c[firstpassage.TargetFirst], s.planned, c[firstpassage.TargetFirst]+unknown, s.planned)
	fmt.Printf("  base(n=%d) F1=%.4f F2=%.4f S=%.4f; scenarios(n=%d) F1=%.4f..%.4f Y(H)=%d censor=%d/%d\n", len(s.base), points[0].FirstCIF, points[0].SecondCIF, points[0].Survival, len(s.allFirst), points[1].FirstCIF, points[2].FirstCIF, points[1].AtRisk, c[firstpassage.Timeout]+c[firstpassage.Censored], len(s.allFirst))
	return points[1].FirstCIF, points[2].FirstCIF, nil
}

// run executes three independent source/task versions; distinct engineered fixtures check adapter mechanics.
// Candle-position is inspired by train.go:label; quote-position by book_v23.py:cycle, not its
// exact private implementation; decision-availability has a different origin and target.
func run() error {
	for _, src := range []source{{"candle-position-v1", 60, true}, {"quote-position-v1", 1, true}, {"quote-availability-v1", 1, false}} {
		if err := audit(context.Background(), src); err != nil {
			return err
		}
	}
	fmt.Println("PASS")
	return nil
}

// main publishes PASS only after every source and cross-package invariant succeeds.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// source=candle-position-v1 grid=60 horizon=6 planned=20 binary-score=9
//   calm planned=10 mature=9 immature=1 target=3 stop=1 timeout=2 loss=1 ambiguous=1 pending=1
//   coverage=52/54 gaps[0,1,2+]=[7 2 0] gap-ticks=[0 2 0] max-gap=1 raw-target-bounds=3/10..7/10
//   base(n=7) F1=0.4643 F2=0.1786 S=0.3571; scenarios(n=8) F1=0.4000..0.5500 Y(H)=2 censor=3/8
//   turbulent planned=10 mature=9 immature=1 target=1 stop=1 timeout=1 loss=2 ambiguous=3 pending=1
//   coverage=47/54 gaps[0,1,2+]=[6 0 3] gap-ticks=[0 0 7] max-gap=3 raw-target-bounds=1/10..8/10
//   base(n=5) F1=0.2500 F2=0.3750 S=0.3750; scenarios(n=8) F1=0.1429..0.6190 Y(H)=1 censor=3/8
// ranking-reversal=true deployment=HOLD
// source=quote-position-v1 grid=1 horizon=6 planned=18 binary-score=11
//   calm planned=9 mature=8 immature=1 target=2 stop=2 timeout=2 loss=1 ambiguous=0 pending=1
//   coverage=46/48 gaps[0,1,2+]=[6 2 0] gap-ticks=[0 2 0] max-gap=1 raw-target-bounds=2/9..5/9
//   base(n=7) F1=0.3143 F2=0.3429 S=0.3429; scenarios(n=7) F1=0.3143..0.3143 Y(H)=2 censor=3/7
//   turbulent planned=9 mature=8 immature=1 target=2 stop=2 timeout=1 loss=2 ambiguous=0 pending=1
//   coverage=41/48 gaps[0,1,2+]=[5 0 3] gap-ticks=[0 0 7] max-gap=3 raw-target-bounds=2/9..6/9
//   base(n=7) F1=0.3889 F2=0.3889 S=0.2222; scenarios(n=7) F1=0.3889..0.3889 Y(H)=1 censor=3/7
// ranking-reversal=false deployment=HOLD
// source=quote-availability-v1 grid=1 horizon=6 planned=16 binary-score=9
//   calm planned=8 mature=7 immature=1 target=3 stop=1 timeout=1 loss=1 ambiguous=0 pending=1
//   coverage=40/42 gaps[0,1,2+]=[5 2 0] gap-ticks=[0 2 0] max-gap=1 raw-target-bounds=3/8..6/8
//   base(n=6) F1=0.5000 F2=0.1667 S=0.3333; scenarios(n=6) F1=0.5000..0.5000 Y(H)=1 censor=2/6
//   turbulent planned=8 mature=7 immature=1 target=1 stop=2 timeout=1 loss=2 ambiguous=0 pending=1
//   coverage=35/42 gaps[0,1,2+]=[4 0 3] gap-ticks=[0 0 7] max-gap=3 raw-target-bounds=1/8..5/8
//   base(n=6) F1=0.2667 F2=0.4667 S=0.2667; scenarios(n=6) F1=0.2667..0.2667 Y(H)=1 censor=3/6
// ranking-reversal=false deployment=HOLD
// PASS
