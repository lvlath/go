//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Shift monitor separates quote availability, conditional spread shift and
// matured forecast quality on a fixed schedule. Run explicitly from module root:
// go run examples/shift_monitor.go
// The engineered sessions illustrate measurement and policy trade-offs; they
// are not historical observations, fitted thresholds or trading advice.
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"time"

	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/numeric/information"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/cusum"
)

const (
	stepNS         = int64(time.Second)
	freshnessNS    = int64(250 * time.Millisecond)
	readyAgeNS     = int64(100 * time.Millisecond)
	staleAgeNS     = int64(500 * time.Millisecond)
	labelHorizonNS = 2 * stepNS
	scoreBins      = 4
	fixedPrior     = .25
	// These illustrative policies are fixed before all monitoring sessions.
	// They are not estimates or calibrated operating thresholds.
	refusalThreshold = .15
	jsThreshold      = .03
	cusumCenter      = .0625
	cusumScale       = .25
	cusumAllowance   = .25
	cusumThreshold   = 1.5
	changeWindow     = 2
)

// The dictionary order is fixed at the adapter boundary, not inferred from
// asof.Status values or the observed contents of a window.
const (
	missingBin = iota
	invalidBin
	staleBin
	readyBin
	availabilityBins
)

const (
	zeroSpreadBin = iota
	narrowSpreadBin
	wideSpreadBin
	spreadBins
)

// session keeps evidence and payloads aligned by source index, and predictions
// aligned by scheduled query index. Cut is fixed before observing outcomes.
// All slices are owned by this fixture, and no future payload is used to join.
type session struct {
	observations  []asof.Observation
	spreads       []int
	queries       []asof.Query
	probabilities []float64
	events        []bool
	labelAt       []int64
	cut           int64
	statusPlan    string
}

// fixture constructs a complete engineered session from an explicit status plan.
// Each character is one scheduled second: M=missing, I=invalid, S=stale, R=ready.
// The first missing slots have no eligible evidence; stale deliveries have an
// old event clock; invalid deliveries are not replaced by earlier usable prices.
// Features are in ticks; zero is a legal ready spread. All forecasts are frozen
// before their two-second labels mature. Time/space O(n) for n scheduled slots.
func fixture(start int64, plan string, wide, bad, lateBad bool) session {
	n := len(plan)
	s := session{
		queries: make([]asof.Query, n), probabilities: make([]float64, n),
		events: make([]bool, n), labelAt: make([]int64, n),
		cut: start + int64(n-1)*stepNS, statusPlan: plan,
	}
	// Fixed engineered values in the original slot order; never fit on a session.
	narrow := [...]int{0, 1, 2, 1, 0, 1, 2, 1}
	wider := [...]int{0, 4, 5, 3, 0, 4, 6, 3}
	probability := [...]float64{0, .125, .25, .125}
	for i, code := range plan {
		q := start + int64(i)*stepNS
		s.queries[i] = asof.Query{DecisionNS: q}
		s.probabilities[i] = probability[i%len(probability)]
		s.labelAt[i] = q + labelHorizonNS
		// The changed regime can first appear in still-unmatured labels.
		s.events[i] = bad || (lateBad && s.labelAt[i] > s.cut)
		if code == 'M' {
			continue
		}
		age := readyAgeNS
		if code == 'S' {
			age = staleAgeNS
		}
		s.observations = append(s.observations, asof.Observation{EventNS: q - age, AvailableNS: q, Valid: code != 'I'})
		spread := narrow[i%len(narrow)]
		if wide {
			spread = wider[i%len(wider)]
		}
		s.spreads = append(s.spreads, spread)
	}
	// Append a future delivery that is not eligible at the fixed decision cut.
	future := s.cut + stepNS
	s.observations = append(s.observations, asof.Observation{EventNS: future, AvailableNS: future, Valid: true})
	s.spreads = append(s.spreads, 999)
	return s
}

// admitted contains causal source matches and availability counts across ALL
// scheduled slots. Spread is read only for Ready; unavailable entries are masked.
// The fixed four-bin dictionary is independent of the Status numeric encoding.
type admitted struct {
	matches []asof.Match
	counts  [availabilityBins]uint64
	spread  []int
}

// align admits one session with explicit resource/freshness budgets, independently
// checks status truth and verifies that changing the unavailable suffix cannot
// change any preceding result. It never discards scheduled rows. O(n+m) time,
// O(n+m) space including the test-only detached suffix copy and join outputs.
func align(ctx context.Context, s session) (admitted, error) {
	opts := asof.Options{MaxAgeNS: freshnessNS, MaxObservations: len(s.observations), MaxQueries: len(s.queries)}
	joined, err := asof.Join(ctx, s.observations, s.queries, opts)
	if err != nil {
		return admitted{}, err
	}
	if len(joined.Matches) != len(s.queries) || joined.Consumed != len(s.observations)-1 {
		return admitted{}, fmt.Errorf("incomplete schedule or future delivery consumed")
	}
	// Change only a future delivery; all earlier matches must remain identical.
	changed := slices.Clone(s.observations)
	changed[len(changed)-1].Valid = false
	probe, err := asof.Join(ctx, changed, s.queries, opts)
	if err != nil {
		return admitted{}, err
	}
	if probe.Consumed != joined.Consumed || !slices.Equal(probe.Matches, joined.Matches) {
		return admitted{}, fmt.Errorf("future suffix changed causal alignment")
	}
	out := admitted{matches: joined.Matches, spread: make([]int, len(s.queries))}
	for i, m := range joined.Matches {
		var bin int
		var code byte
		switch m.Status {
		case asof.Missing:
			bin, code = missingBin, 'M'
		case asof.Invalid:
			bin, code = invalidBin, 'I'
		case asof.Stale:
			bin, code = staleBin, 'S'
		case asof.Ready:
			bin, code = readyBin, 'R'
		default:
			return admitted{}, fmt.Errorf("unknown availability status at %d", i)
		}
		if code != s.statusPlan[i] {
			return admitted{}, fmt.Errorf("status at %d: got %c want %c", i, code, s.statusPlan[i])
		}
		out.counts[bin]++
		if m.Status == asof.Ready {
			if m.Index < 0 || m.Index >= len(s.spreads) || s.observations[m.Index].AvailableNS > s.queries[i].DecisionNS || m.AgeNS > freshnessNS {
				return admitted{}, fmt.Errorf("invalid ready source coordinate at %d", i)
			}
			out.spread[i] = s.spreads[m.Index]
		}
	}
	return out, nil
}

// spreadBin maps a ready nonnegative spread to a frozen dictionary: 0, 1-2,
// and >=3 ticks. The bounds are not re-estimated on either monitoring window.
// Time and space O(1).
func spreadBin(ticks int) int {
	if ticks == 0 {
		return zeroSpreadBin
	}
	if ticks <= 2 {
		return narrowSpreadBin
	}
	return wideSpreadBin
}

// comparison reports all denominators, independent shifts and matured losses.
// The paired rows share relative slot classes and a common eligibility policy;
// no inference is made about excluded positions or unripe targets.
type comparison struct {
	leftAvailability, rightAvailability [availabilityBins]uint64
	leftFeature, rightFeature           [spreadBins]uint64
	availabilityMax, featureMax         int
	referenceBrier                      float64
	availability, feature               float64
	refusals                            float64
	commonReady, paired, zeroForecasts  int
	modelBrier, priorBrier              float64
	upCrossings                         int
	firstUp                             int64
}

// compare preserves original schedule coordinates and builds a common mask for
// the reference/candidate overlap. It computes two JS values, scores both
// forecasts on the same matured ready rows, and passes only included loss slots
// to CUSUM with an explicit gap mask. O(n+m+k) time and space including outputs;
// k is the small fixed dictionary size. No threshold or model is trained here.
func compare(ctx context.Context, ref, cur session) (comparison, error) {
	a, err := align(ctx, ref)
	if err != nil {
		return comparison{}, err
	}
	b, err := align(ctx, cur)
	if err != nil {
		return comparison{}, err
	}
	availability, err := information.JensenShannon(ctx, a.counts[:], b.counts[:], availabilityBins)
	if err != nil {
		return comparison{}, err
	}
	if availability.LeftTotal != uint64(len(ref.queries)) || availability.RightTotal != uint64(len(cur.queries)) {
		return comparison{}, fmt.Errorf("lost scheduled availability slots")
	}
	var leftFeature, rightFeature [spreadBins]uint64
	leftRows := make([]forecastscore.BinaryRow, len(ref.queries))
	rightRows := make([]forecastscore.BinaryRow, len(cur.queries))
	common := 0
	// Relative slot classes are explicitly paired only on their overlap. Both
	// model-valid masks use the same feature availability, independently of labels.
	for i := 0; i < min(len(leftRows), len(rightRows)); i++ {
		ready := a.matches[i].Status == asof.Ready && b.matches[i].Status == asof.Ready
		mature := ref.labelAt[i] <= ref.cut && cur.labelAt[i] <= cur.cut
		if ready {
			common++
			leftFeature[spreadBin(a.spread[i])]++
			rightFeature[spreadBin(b.spread[i])]++
		}
		leftRows[i] = forecastscore.BinaryRow{ModelValid: ready, BaselineValid: ready, EventValid: mature}
		rightRows[i] = forecastscore.BinaryRow{ModelValid: ready, BaselineValid: ready, EventValid: mature}
		if ready {
			leftRows[i].Model, leftRows[i].Baseline = ref.probabilities[i], fixedPrior
			rightRows[i].Model, rightRows[i].Baseline = cur.probabilities[i], fixedPrior
		}
		if mature {
			leftRows[i].Event, rightRows[i].Event = ref.events[i], cur.events[i]
		}
	}
	feature, err := information.JensenShannon(ctx, leftFeature[:], rightFeature[:], spreadBins)
	if err != nil {
		return comparison{}, err
	}
	if feature.LeftTotal != uint64(common) || feature.RightTotal != uint64(common) {
		return comparison{}, fmt.Errorf("feature cohort mismatch")
	}
	leftScore, err := forecastscore.ScoreBinary(ctx, leftRows, scoreBins)
	if err != nil {
		return comparison{}, err
	}
	rightScore, err := forecastscore.ScoreBinary(ctx, rightRows, scoreBins)
	if err != nil {
		return comparison{}, err
	}
	if !leftScore.Defined || !rightScore.Defined || leftScore.Rows != len(leftRows) || rightScore.Rows != len(rightRows) || leftScore.Paired != rightScore.Paired || len(leftScore.Included) != len(leftRows) || len(rightScore.Included) != len(rightRows) {
		return comparison{}, fmt.Errorf("undefined or inconsistent forecast cohorts")
	}
	losses := make([]float64, len(rightRows))
	zeroForecasts, paired := 0, 0
	var modelSum, priorSum float64
	for i, row := range rightRows {
		// Assert the common matured mask independently of forecastscore's result.
		want := i < len(leftRows) && row.ModelValid && row.BaselineValid && row.EventValid
		if rightScore.Included[i] != want || (i < len(leftRows) && leftScore.Included[i] != want) {
			return comparison{}, fmt.Errorf("paired row mismatch at %d", i)
		}
		if !want {
			continue
		}
		paired++
		if row.Model == 0 {
			zeroForecasts++
		}
		actual := 0.0
		if row.Event {
			actual = 1
		}
		delta := row.Model - actual
		losses[i] = delta * delta
		modelSum += losses[i]
		baseDelta := row.Baseline - actual
		priorSum += baseDelta * baseDelta
	}
	if paired != rightScore.Paired || zeroForecasts == 0 || rightScore.Model.Brier != modelSum/float64(paired) || rightScore.Baseline.Brier != priorSum/float64(paired) {
		return comparison{}, fmt.Errorf("independent loss or zero-forecast check failed")
	}
	// Do not compact gaps: the detector receives the original schedule and mask.
	// Its fixed baseline is expressed in squared-probability loss units.
	detected, err := cusum.Analyze(ctx, losses, rightScore.Included, cusum.Options{Center: cusumCenter, Scale: cusumScale, Allowance: cusumAllowance, Threshold: cusumThreshold})
	if err != nil {
		return comparison{}, err
	}
	if detected.Final.Next != int64(len(rightRows)) {
		return comparison{}, fmt.Errorf("CUSUM lost schedule coordinates")
	}
	up, first := 0, int64(-1)
	for _, event := range detected.Events {
		if event.Index < 0 || event.Index >= int64(len(rightRows)) || !rightScore.Included[event.Index] {
			return comparison{}, fmt.Errorf("alarm outside matured cohort")
		}
		if event.Side == cusum.Up {
			if up == 0 {
				first = event.Index
			}
			up++
		}
	}
	refReject := 1 - float64(a.counts[readyBin])/float64(availability.LeftTotal)
	curReject := 1 - float64(b.counts[readyBin])/float64(availability.RightTotal)
	return comparison{leftAvailability: a.counts, rightAvailability: b.counts, leftFeature: leftFeature, rightFeature: rightFeature, availabilityMax: availability.MaxIndex, featureMax: feature.MaxIndex, referenceBrier: leftScore.Model.Brier, availability: availability.Nats, feature: feature.Nats, refusals: math.Abs(curReject - refReject), commonReady: common, paired: paired, zeroForecasts: zeroForecasts, modelBrier: rightScore.Model.Brier, priorBrier: rightScore.Baseline.Brier, upCrossings: up, firstUp: first}, nil
}

// policyStats separates alarms in benign windows from detection of the engineered
// outcome regime. Delay is measured in monitoring windows, not sample time.
// A missing first alarm is reported explicitly instead of as zero delay.
type policyStats struct{ falseAlarms, first int }

// observe updates the pre-change count and first post-change crossing. O(1).
func (p *policyStats) observe(window int, alarm bool) {
	if !alarm {
		return
	}
	if window < changeWindow {
		p.falseAlarms++
		return
	}
	if p.first < 0 {
		p.first = window
	}
}

// run executes a reference plus five independent monitoring windows with fixed
// policies. Window 1 has a benign spread change, window 2 begins the engineered
// outcome regime with unripe failures, and windows 3-4 have matured failures.
// Rejection counts alone cannot distinguish changes in rejection composition.
func run(ctx context.Context) error {
	ref := fixture(10*stepNS, "MRRIRRSRIRRRRRRR", false, false, false)
	fixtures := []session{
		fixture(100*stepNS, "MRRIRRSRIRRRRRRR", false, false, false),
		fixture(200*stepNS, "MRRIRRSRIRRRRRRRRRRR", true, false, false),
		fixture(300*stepNS, "MRRSRRSRSRRRRRRR", true, false, true),
		fixture(400*stepNS, "MRRSRRSRSRSRRRRRRRRR", true, true, false),
		fixture(500*stepNS, "MRRSRRSRSRRRRRRR", true, true, false),
	}
	availabilityNames := [availabilityBins]string{"missing", "invalid", "stale", "ready"}
	spreadNames := [spreadBins]string{"0", "1-2", ">=3"}
	labels := [3]string{"refusal-rate", "JS", "JS+upward-CUSUM"}
	policies := [3]policyStats{{first: -1}, {first: -1}, {first: -1}}
	fmt.Println("engineered sessions; frozen policies; delay measured in windows")
	for i, cur := range fixtures {
		r, err := compare(ctx, ref, cur)
		if err != nil {
			return fmt.Errorf("window %d: %w", i, err)
		}
		jsAlarm := max(r.availability, r.feature) >= jsThreshold
		alarms := [3]bool{r.refusals >= refusalThreshold, jsAlarm, jsAlarm && r.upCrossings > 0}
		for j, alarm := range alarms {
			policies[j].observe(i, alarm)
		}
		fmt.Printf("w=%d scheduled=%d/%d joint-ready=%d paired=%d zero=%d\n", i, len(ref.queries), len(cur.queries), r.commonReady, r.paired, r.zeroForecasts)
		fmt.Printf("  refusal-delta=%.3f availability=%.6f feature=%.6f\n", r.refusals, r.availability, r.feature)
		fmt.Printf("  availability counts=%v -> %v max=%s; spread counts=%v -> %v max=%s\n", r.leftAvailability, r.rightAvailability, availabilityNames[r.availabilityMax], r.leftFeature, r.rightFeature, spreadNames[r.featureMax])
		fmt.Printf("  Brier reference=%.6f model=%.6f prior=%.6f upward=%d first=%d alarms=%t/%t/%t\n", r.referenceBrier, r.modelBrier, r.priorBrier, r.upCrossings, r.firstUp, alarms[0], alarms[1], alarms[2])
	}
	// Qualitative oracle: one benign feature shift, one delayed mature-error
	// confirmation, and a rate-only miss; not fitted using the measured outputs.
	if policies[0].first != -1 || policies[0].falseAlarms != 0 || policies[1].first != changeWindow || policies[1].falseAlarms != 1 || policies[2].first != changeWindow+1 || policies[2].falseAlarms != 0 {
		return fmt.Errorf("policy fixture did not separate false alarms, delay and miss")
	}
	for i, p := range policies {
		if p.first < 0 {
			fmt.Printf("%s false-alarms=%d delay=NA missed=true\n", labels[i], p.falseAlarms)
			continue
		}
		fmt.Printf("%s false-alarms=%d delay=%d missed=false\n", labels[i], p.falseAlarms, p.first-changeWindow)
	}
	fmt.Println("PASS shift_monitor: no automatic retraining")
	return nil
}

// main reports an explicit failure status instead of publishing a partial PASS.
func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// engineered sessions; frozen policies; delay measured in windows
// w=0 scheduled=16/16 joint-ready=12 paired=10 zero=2
//   refusal-delta=0.000 availability=0.000000 feature=0.000000
//   availability counts=[1 2 1 12] -> [1 2 1 12] max=missing; spread counts=[2 10 0] -> [2 10 0] max=0
//   Brier reference=0.021875 model=0.021875 prior=0.062500 upward=0 first=-1 alarms=false/false/false
// w=1 scheduled=16/20 joint-ready=12 paired=10 zero=2
//   refusal-delta=0.050 availability=0.001795 feature=0.577623
//   availability counts=[1 2 1 12] -> [1 2 1 16] max=invalid; spread counts=[2 10 0] -> [2 0 10] max=1-2
//   Brier reference=0.021875 model=0.021875 prior=0.062500 upward=0 first=-1 alarms=false/true/false
// w=2 scheduled=16/16 joint-ready=12 paired=10 zero=2
//   refusal-delta=0.000 availability=0.059673 feature=0.577623
//   availability counts=[1 2 1 12] -> [1 0 3 12] max=invalid; spread counts=[2 10 0] -> [2 0 10] max=1-2
//   Brier reference=0.021875 model=0.021875 prior=0.062500 upward=0 first=-1 alarms=false/true/false
// w=3 scheduled=16/20 joint-ready=11 paired=9 zero=2
//   refusal-delta=0.000 availability=0.062605 feature=0.567120
//   availability counts=[1 2 1 12] -> [1 0 4 15] max=invalid; spread counts=[2 9 0] -> [2 0 9] max=1-2
//   Brier reference=0.017361 model=0.795139 prior=0.562500 upward=9 first=1 alarms=false/true/true
// w=4 scheduled=16/16 joint-ready=12 paired=10 zero=2
//   refusal-delta=0.000 availability=0.059673 feature=0.577623
//   availability counts=[1 2 1 12] -> [1 0 3 12] max=invalid; spread counts=[2 10 0] -> [2 0 10] max=1-2
//   Brier reference=0.021875 model=0.771875 prior=0.562500 upward=10 first=1 alarms=false/true/true
// refusal-rate false-alarms=0 delay=NA missed=true
// JS false-alarms=1 delay=0 missed=false
// JS+upward-CUSUM false-alarms=0 delay=1 missed=false
// PASS shift_monitor: no automatic retraining
