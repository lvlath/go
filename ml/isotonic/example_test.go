// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic_test demonstrates immutable probability calibration pipelines.
// All data are engineered, deterministic operational fixtures, not collected evidence.
package isotonic_test

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/ml/isotonic"
)

// ExampleFit_repeatedScores calibrates a predictive-maintenance alarm score.
// The engineering team wants an estimated probability of a confirmed bearing
// fault within seven days, not the arbitrary 0..100 alarm scale of a device.
//
// Scenario:
//   - Six score bands are emitted by a fixed firmware version. Twelve disjoint
//     inspection batches provide counts of healthy and faulty machines.
//   - The rates at scores 40 and 55 violate the desired increasing relation;
//     noisy adjacent bands should pool rather than create an inverted risk rank.
//   - A later maintenance shift evaluates four assets, including a score inside
//     the pooled plateau and a previously unseen intermediate score.
//
// Process:
//   - Fit from known seven-day outcomes only; aggregate identical score values.
//   - Inspect the exact counts and use Linear/Reject for an in-domain review list.
//   - Apply a predeclared 15% review threshold outside the calibration kernel.
//
// Fixture: engineered fleet inspections; one count per independently observed asset.
// Complexity: O(n log n) fit, O(B) audit, O(log B) query plus bounded rational work.
func ExampleFit_repeatedScores() {
	// Unsorted batches retain separate positive and negative rows at each score.
	rows := []isotonic.Observation{
		obs(55, 1, 12), obs(20, 0, 98), obs(40, 1, 18), obs(85, 0, 48),
		obs(70, 0, 72), obs(10, 1, 1), obs(55, 0, 88), obs(20, 1, 2),
		obs(40, 0, 82), obs(85, 1, 52), obs(70, 1, 28), obs(10, 0, 99),
	}
	model, err := isotonic.Fit(context.Background(), rows)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	// Expose support, not just the rounded rate, for a low-sample review.
	plateaus, err := model.Blocks()
	if err != nil {
		fmt.Println("blocks:", err)
		return
	}
	for _, b := range plateaus {
		fmt.Printf("firmware scores %.0f..%.0f: faults=%d/%d rows=%d knots=%d\n", b.Low, b.High, b.Positives, b.Total, b.Rows, b.Knots)
	}
	const reviewThreshold = .15 // Caller-owned inspection policy, chosen before this shift.
	for _, asset := range []struct {
		id    string
		score float64
	}{{"P-104", 20}, {"P-207", 47}, {"P-312", 62.5}, {"P-418", 85}} {
		p, err := model.PredictLinear(asset.score, isotonic.Reject)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		fmt.Printf("asset=%s score=%.1f risk=%.1f%% support=%d:%d review=%t\n", asset.id, asset.score, 100*p.Probability, p.LowerBlock, p.UpperBlock, p.Probability >= reviewThreshold)
	}
	// Output:
	// firmware scores 10..10: faults=1/100 rows=2 knots=1
	// firmware scores 20..20: faults=2/100 rows=2 knots=1
	// firmware scores 40..55: faults=30/200 rows=4 knots=2
	// firmware scores 70..70: faults=28/100 rows=2 knots=1
	// firmware scores 85..85: faults=52/100 rows=2 knots=1
	// asset=P-104 score=20.0 risk=2.0% support=1:1 review=false
	// asset=P-207 score=47.0 risk=15.0% support=2:2 review=true
	// asset=P-312 score=62.5 risk=21.5% support=2:3 review=true
	// asset=P-418 score=85.0 risk=52.0% support=4:4 review=true
}

// ExampleFit_reversedRanking detects a score-orientation defect during migration.
// A service monitoring team receives a new health score whose larger values
// actually mean healthier nodes, while the intended target is a 30-minute outage.
//
// Scenario:
//   - Twelve completed reliability cohorts span six distinct score levels.
//   - Every observed outage rate decreases with score, contradicting the approved
//     nondecreasing calibration direction. A one-plateau fit is a valid diagnosis.
//   - The release reviewer compares three later scores and declines score-based
//     prioritization when the fitted map has no discriminatory structure.
//
// Fixture: engineered node cohorts, not a service-level reliability estimate.
// A one-block result alone does not prove reversed orientation; the source
// metadata and independent outcome study are needed before changing direction.
func ExampleFit_reversedRanking() {
	// Each score band describes 100 nodes with known 30-minute outcomes.
	rows := []isotonic.Observation{
		obs(10, 1, 36), obs(10, 0, 64), obs(20, 1, 30), obs(20, 0, 70),
		obs(30, 1, 24), obs(30, 0, 76), obs(40, 1, 18), obs(40, 0, 82),
		obs(50, 1, 12), obs(50, 0, 88), obs(60, 1, 6), obs(60, 0, 94),
	}
	model, err := isotonic.Fit(context.Background(), rows)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	plateaus, err := model.Blocks()
	if err != nil {
		fmt.Println("blocks:", err)
		return
	}
	fmt.Printf("plateaus=%d support=%d/%d span=%.0f..%.0f knots=%d\n", len(plateaus), plateaus[0].Positives, plateaus[0].Total, plateaus[0].Low, plateaus[0].High, plateaus[0].Knots)
	for _, s := range []float64{12, 35, 58} {
		p, err := model.PredictStepLeft(s, isotonic.Reject)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		fmt.Printf("health=%.0f outage-risk=%.2f support=%d:%d\n", s, p.Probability, p.LowerBlock, p.UpperBlock)
	}
	// The policy belongs to the release audit; isotonic neither flips nor rejects orientation.
	fmt.Printf("score-ranked rollout eligible=%t\n", len(plateaus) > 1)
	// Output:
	// plateaus=1 support=126/600 span=10..60 knots=6
	// health=12 outage-risk=0.21 support=0:0
	// health=35 outage-risk=0.21 support=0:0
	// health=58 outage-risk=0.21 support=0:0
	// score-ranked rollout eligible=false
}

// ExampleFit_gapPolicy compares two predeclared continuations for a payment review score.
// A fraud team calibrates the probability of a confirmed dispute in a fixed 60-day window.
//
// Scenario:
//   - Legacy firmware emits six coarse score levels; a new device emits intermediate
//     scores in the same validated coordinate. Twelve matured cohorts provide labels.
//   - StepLeft retains a left frequency between score levels; Linear models a
//     monotone transition. These are alternative assumptions, not different fits.
//   - The review queue compares their outcomes at a fixed 10% inspection threshold.
//
// Fixture: engineered payment outcomes. Neither continuation is established as
// superior by the fitting objective; choose a policy on independent evidence.
func ExampleFit_gapPolicy() {
	rows := []isotonic.Observation{
		obs(100, 0, 198), obs(100, 1, 2), obs(200, 0, 194), obs(200, 1, 6),
		obs(300, 0, 188), obs(300, 1, 12), obs(500, 0, 164), obs(500, 1, 36),
		obs(650, 0, 142), obs(650, 1, 58), obs(800, 0, 120), obs(800, 1, 80),
	}
	model, err := isotonic.Fit(context.Background(), rows)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	const review = .10 // External, precommitted manual-review threshold.
	for _, score := range []float64{300, 400, 450, 500} {
		// The two wrappers delegate to Predict without discarding provenance.
		step, err := model.PredictStepLeft(score, isotonic.Reject)
		if err != nil {
			fmt.Println("step:", err)
			return
		}
		linear, err := model.PredictLinear(score, isotonic.Reject)
		if err != nil {
			fmt.Println("linear:", err)
			return
		}
		fmt.Printf("score=%.0f support=%d:%d step=%.3f linear=%.3f review=%t/%t\n", score, step.LowerBlock, step.UpperBlock, step.Probability, linear.Probability, step.Probability >= review, linear.Probability >= review)
	}
	// Output:
	// score=300 support=2:2 step=0.060 linear=0.060 review=false/false
	// score=400 support=2:3 step=0.060 linear=0.120 review=false/true
	// score=450 support=2:3 step=0.060 linear=0.150 review=false/true
	// score=500 support=3:3 step=0.180 linear=0.180 review=true/true
}

// ExampleFit_domainShift monitors a network capacity model during a demand surge.
// A score from the frozen workload model estimates whether a service misses its
// latency objective in the next five minutes; new traffic extends its score range.
//
// Scenario:
//   - Six training-day score levels have 200 matured windows per level.
//   - Twelve later service observations include both lower and higher unseen
//     scores. Clamp supplies a probability for reporting but flags the range shift;
//     Reject deliberately withholds it for workflows requiring supported scores.
//   - The two policies are evaluated on the same query list, never by deleting
//     outside-domain cases from the coverage denominator.
//
// Fixture: engineered nonoverlapping service windows; no claim about production SLOs.
func ExampleFit_domainShift() {
	rows := []isotonic.Observation{
		obs(20, 0, 198), obs(20, 1, 2), obs(40, 0, 194), obs(40, 1, 6),
		obs(60, 0, 180), obs(60, 1, 20), obs(80, 0, 160), obs(80, 1, 40),
		obs(100, 0, 120), obs(100, 1, 80), obs(120, 0, 80), obs(120, 1, 120),
	}
	model, err := isotonic.Fit(context.Background(), rows)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	queries := []float64{10, 20, 30, 60, 75, 100, 120, 125, 140, 160, 85, 15}
	outside, rejected, lower, upper := 0, 0, 0, 0
	for _, s := range queries {
		p, err := model.PredictLinear(s, isotonic.Clamp)
		if err != nil {
			fmt.Println("clamp:", err)
			return
		}
		if p.Outside {
			outside++
			if s < 20 {
				lower++
			} else {
				upper++
			}
			fmt.Printf("range alert score=%.0f probability=%.2f support=%d\n", s, p.Probability, p.LowerBlock)
		}
		q, err := model.PredictLinear(s, isotonic.Reject)
		if errors.Is(err, isotonic.ErrOutOfRange) {
			rejected++
		} else if err != nil || q == nil || *q != *p {
			fmt.Println("unexpected rejection or in-domain mismatch")
			return
		}
	}
	fmt.Printf("queries=%d outside=%d low=%d high=%d rejected=%d supported=%d\n", len(queries), outside, lower, upper, rejected, len(queries)-rejected)
	// Output:
	// range alert score=10 probability=0.01 support=0
	// range alert score=125 probability=0.60 support=5
	// range alert score=140 probability=0.60 support=5
	// range alert score=160 probability=0.60 support=5
	// range alert score=15 probability=0.01 support=0
	// queries=12 outside=5 low=2 high=3 rejected=5 supported=7
}

// ExampleFit_rareEvent audits a low-frequency operational event on an independent week.
// A fixed upstream score estimates whether a shipment misses a 24-hour dispatch window.
//
// Scenario:
//   - Six historical score levels and 12 compressed outcome records represent
//     1,200 previously matured shipments. The raw model is overconfident and a
//     local monotonicity violation needs pooling.
//   - A disjoint later week supplies 1,200 matured shipments with 30 late events
//     (2.5%). The constant reference is frozen from the calibration cohort.
//   - Compare weighted Brier and strict natural-log loss on exactly those outcomes.
//     A single-class zero-risk fit is also stress-tested against a positive event.
//
// Fixture: engineered independent shipment counts, not historical company data.
// Process: train once, freeze Linear/Clamp, publish probabilities, then score known
// outcomes. In production persist those probabilities before outcomes mature.
func ExampleFit_rareEvent() {
	rows := []isotonic.Observation{
		obs(.02, 0, 198), obs(.02, 1, 2), obs(.04, 0, 196), obs(.04, 1, 4),
		obs(.06, 0, 194), obs(.06, 1, 6), obs(.08, 0, 196), obs(.08, 1, 4),
		obs(.10, 0, 194), obs(.10, 1, 6), obs(.12, 0, 190), obs(.12, 1, 10),
	}
	model, err := isotonic.Fit(context.Background(), rows)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	plateaus, err := model.Blocks()
	if err != nil {
		fmt.Println("blocks:", err)
		return
	}
	var positive, total uint64
	for _, b := range plateaus {
		positive += b.Positives
		total += b.Total
	}
	baseline := float64(positive) / float64(total) // Frozen reference, never test prevalence.
	// Known labels are stored separately from score coordinates. The fixture's counts
	// represent disjoint shipments in each band, not repeat views of the same shipment.
	later := []struct {
		score  float64
		events uint64
	}{
		{.01, 2}, {.04, 3}, {.06, 5}, {.08, 4}, {.10, 6}, {.14, 10},
	}
	const bandTotal uint64 = 200
	predictions := make([]*isotonic.PredictionResult, len(later))
	for i, band := range later {
		p, err := model.PredictLinear(band.score, isotonic.Clamp)
		if err != nil {
			fmt.Println("predict:", err)
			return
		}
		predictions[i] = p
	}
	var brier, logLoss [3]float64
	var events, outside uint64
	for i, band := range later {
		p := predictions[i]
		events += band.events
		if p.Outside {
			outside += bandTotal
		}
		for j, q := range []float64{baseline, band.score, p.Probability} {
			// Sum the two known outcome contributions. Never evaluate 0*log(0).
			for _, y := range []uint8{0, 1} {
				count := bandTotal - band.events
				if y == 1 {
					count = band.events
				}
				if count == 0 {
					continue
				}
				d := q - float64(y)
				brier[j] += float64(count) * d * d
				if y == 1 {
					logLoss[j] -= float64(count) * math.Log(q)
				} else {
					logLoss[j] -= float64(count) * math.Log1p(-q)
				}
			}
		}
	}
	denominator := float64(uint64(len(later)) * bandTotal)
	fmt.Printf("calibration blocks=%d reference=%.4f later events=%d/%.0f outside=%d\n", len(plateaus), baseline, events, denominator, outside)
	for j, name := range []string{"frequency", "raw", "isotonic"} {
		fmt.Printf("%s Brier=%.6f logloss=%.6f\n", name, brier[j]/denominator, logLoss[j]/denominator)
	}
	// Strict log loss must expose, not mask, a contradicted exact zero.
	zero, err := isotonic.Fit(context.Background(), []isotonic.Observation{obs(.02, 0, 200)})
	if err != nil {
		fmt.Println("stress fit:", err)
		return
	}
	p, err := zero.PredictLinear(.02, isotonic.Reject)
	if err != nil {
		fmt.Println("stress prediction:", err)
		return
	}
	fmt.Printf("contradicted zero probability has infinite loss=%t\n", math.IsInf(-math.Log(p.Probability), 1))
	// Output:
	// calibration blocks=5 reference=0.0267 later events=30/1200 outside=400
	// frequency Brier=0.024378 logloss=0.116961
	// raw Brier=0.027283 logloss=0.136709
	// isotonic Brier=0.024217 logloss=0.113889
	// contradicted zero probability has infinite loss=true
}
