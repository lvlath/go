// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk_test demonstrates operational cohort analysis.
// All histories are engineered, not confidential fleet, customer or execution records.
package competingrisk_test

import (
	"context"
	"fmt"

	"github.com/lvlath/go/evaluation/competingrisk"
)

// ExampleEstimate_equipment separates electrical and mechanical first failures.
//
// Scenario:
//   - Sixteen identical drive assemblies enter service together, measured in operating weeks.
//   - Preventive retirement and the administrative observation cutoff right-censor units.
//   - A maintenance lead compares both failure causes at weeks 8 and 16 without attributing
//     retired equipment to either cause or assuming that it could not fail later.
//
// Process: build the full fleet, estimate once, then read multiple common-horizon points.
// Use case: plan which inspection program deserves further investigation; CIF is not a
// component-level forecast or proof that preventive maintenance is effective.
func ExampleEstimate_equipment() {
	const fleetSize = 16
	// One first outcome per asset; the grid unit is one completed operating week.
	rows := []competingrisk.Subject{
		row(2, competingrisk.First), row(3, competingrisk.Second), row(4, competingrisk.Censor), row(4, competingrisk.First),
		row(5, competingrisk.Second), row(6, competingrisk.First), row(7, competingrisk.Censor), row(8, competingrisk.Second),
		row(9, competingrisk.First), row(10, competingrisk.Second), row(10, competingrisk.Censor), row(12, competingrisk.First),
		row(13, competingrisk.Second), row(16, competingrisk.Censor), row(16, competingrisk.Censor), row(16, competingrisk.Censor),
	}
	curve, err := competingrisk.Estimate(context.Background(), rows, fleetSize)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Reuse the curve: every subsequent query requires only binary search.
	for _, week := range []int64{8, 16} {
		p, ok := curve.At(week)
		if !ok {
			fmt.Println("unsupported week:", week)
			return
		}
		fmt.Printf("week=%d risk-before=%d electrical=%.4f mechanical=%.4f event-free=%.4f\n", p.Time, p.AtRisk, p.FirstCIF, p.SecondCIF, p.Survival)
	}
	// The raw fraction has the fixed fleet denominator; it is not the CIF.
	observed := 0
	for _, p := range curve.Points {
		observed += p.FirstCount
	}
	fmt.Printf("fleet=%d observed-electrical=%d/%d\n", curve.Initial, observed, fleetSize)
	// Output:
	// week=8 risk-before=9 electrical=0.1927 mechanical=0.2054 event-free=0.6019
	// week=16 risk-before=3 electrical=0.3582 mechanical=0.3709 event-free=0.2708
	// fleet=16 observed-electrical=5/16
}

// ExampleEstimate_jobs analyzes job completion, terminal failure and missing monitoring.
//
// Scenario: twenty recovery jobs start on a common minute grid after a service interruption.
// Successful jobs and terminal errors compete. Monitor disconnects are neither outcome.
// The operations lead needs the cumulative chance of completion by the 15-minute SLO,
// the terminal-error incidence, and the risk support at the requested checkpoint.
// Process: use EstimateAt for one query; separately count observed completions by the deadline.
// Notes: no inference about retries or service-wide causal effects is made.
func ExampleEstimate_jobs() {
	const deadline int64 = 15
	const jobBudget = 20
	rows := []competingrisk.Subject{
		row(2, competingrisk.First), row(3, competingrisk.First), row(4, competingrisk.Second), row(5, competingrisk.Censor),
		row(6, competingrisk.First), row(7, competingrisk.First), row(8, competingrisk.Second), row(9, competingrisk.Censor),
		row(10, competingrisk.First), row(10, competingrisk.First), row(11, competingrisk.Second), row(12, competingrisk.First),
		row(13, competingrisk.Censor), row(14, competingrisk.Second), row(15, competingrisk.First), row(15, competingrisk.Censor),
		row(16, competingrisk.First), row(18, competingrisk.Second), row(20, competingrisk.Censor), row(20, competingrisk.Censor),
	}
	p, ok, err := competingrisk.EstimateAt(context.Background(), rows, jobBudget, deadline)
	if err != nil || !ok {
		fmt.Println("query unavailable:", err)
		return
	}
	// Count the observed completions and observation losses without conditioning on success.
	completed, lost := 0, 0
	for _, r := range rows {
		if r.Duration <= deadline {
			if r.Cause == competingrisk.First {
				completed++
			}
			if r.Cause == competingrisk.Censor {
				lost++
			}
		}
	}
	fmt.Printf("minute=%d completion=%.4f terminal-error=%.4f unresolved=%.4f\n", p.Time, p.FirstCIF, p.SecondCIF, p.Survival)
	fmt.Printf("risk-before=%d observed-completions=%d/%d monitor-loss=%d\n", p.AtRisk, completed, len(rows), lost)
	// Output:
	// minute=15 completion=0.4447 terminal-error=0.2265 unresolved=0.3289
	// risk-before=6 observed-completions=8/20 monitor-loss=4
}

// ExampleEstimate_horizon illustrates an administrative deadline for diagnostic testing.
//
// Scenario: sixteen laboratory samples are followed for 48 hours; two exclusive terminal
// outcomes are a confirmed result and an unusable specimen. Samples still processing at the
// deadline are event-free through H, not failed. There is no earlier loss in this fixture.
// Process: estimate the final observed point, reconcile the raw counts, then check support.
// Use case: quantify turnaround and specimen quality without equating timeout with failure.
func ExampleEstimate_horizon() {
	const horizon int64 = 48
	const sampleBudget = 16
	rows := []competingrisk.Subject{
		row(4, competingrisk.First), row(8, competingrisk.Second), row(10, competingrisk.First), row(12, competingrisk.First),
		row(16, competingrisk.Second), row(20, competingrisk.First), row(24, competingrisk.First), row(30, competingrisk.Second),
		row(36, competingrisk.First), row(40, competingrisk.First), row(horizon, competingrisk.First), row(horizon, competingrisk.Censor),
		row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor),
	}
	p, err := competingrisk.EstimateFinal(context.Background(), rows, sampleBudget)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// The horizon contains a result and five administrative censors at the same tick.
	fmt.Printf("hour=%d risk-before=%d same-hour-result=%d timeout=%d\n", p.Time, p.AtRisk, p.FirstCount, p.Censored)
	fmt.Printf("result=%.4f unusable=%.4f still-processing=%.4f\n", p.FirstCIF, p.SecondCIF, p.Survival)
	_, available, err := competingrisk.EstimateAt(context.Background(), rows, sampleBudget, horizon+1)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("hour-%d-supported=%t\n", horizon+1, available)
	// Output:
	// hour=48 risk-before=6 same-hour-result=1 timeout=5
	// result=0.5000 unusable=0.1875 still-processing=0.3125
	// hour-49-supported=false
}

// ExampleEstimate_outage diagnoses competing events under missing quote observations.
//
// Scenario: sixteen fixed-duration paper-trading episodes start on a second grid. A target
// and stop compete. For four lost trajectories the last jointly confirmed tick is retained,
// including zero. A recovered quote cannot determine the missing ordering. All episodes are
// calendar-mature; remaining event-free histories are censored at 30 seconds.
// Process: retain the initial denominator, inspect risk support and separate actual unknowns
// from known timeouts. These synthetic numbers demonstrate diagnostics, not trading skill.
func ExampleEstimate_outage() {
	const horizon int64 = 30
	const cohortSize = 16
	rows := []competingrisk.Subject{
		row(0, competingrisk.Censor), row(3, competingrisk.Censor), row(5, competingrisk.First), row(5, competingrisk.Second),
		row(8, competingrisk.Censor), row(10, competingrisk.First), row(12, competingrisk.Second), row(15, competingrisk.Censor),
		row(16, competingrisk.First), row(18, competingrisk.Second), row(20, competingrisk.First), row(22, competingrisk.Second),
		row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor), row(horizon, competingrisk.Censor),
	}
	curve, err := competingrisk.Estimate(context.Background(), rows, cohortSize)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	wins, unknown := 0, 0
	for _, r := range rows {
		if r.Cause == competingrisk.First {
			wins++
		}
		// In this fixture only pre-horizon censors represent unknown outcomes.
		if r.Cause == competingrisk.Censor && r.Duration < horizon {
			unknown++
		}
	}
	for _, tick := range []int64{0, 15, horizon} {
		p, ok := curve.At(tick)
		if !ok {
			fmt.Println("unsupported tick:", tick)
			return
		}
		fmt.Printf("second=%d risk-before=%d censors=%d target=%.4f stop=%.4f\n", p.Time, p.AtRisk, p.Censored, p.FirstCIF, p.SecondCIF)
	}
	fmt.Printf("raw-target-bounds=%d/%d..%d/%d (not confidence limits)\n", wins, cohortSize, wins+unknown, cohortSize)
	// Output:
	// second=0 risk-before=16 censors=1 target=0.0000 stop=0.0000
	// second=15 risk-before=9 censors=1 target=0.1494 stop=0.1494
	// second=30 risk-before=4 censors=4 target=0.3247 stop=0.3247
	// raw-target-bounds=4/16..8/16 (not confidence limits)
}

// ExampleEstimate_symmetry audits a migration of terminal outcome codes.
//
// Scenario: sixteen incident tickets leave investigation through mitigation or escalation;
// shift handovers and end-of-audit censoring remove monitoring. A reporting migration swaps
// the code assignments. Compare every probability point and integer cause count, not just the
// terminal total, to detect an order-dependent implementation or mislabeled dashboard.
func ExampleEstimate_symmetry() {
	rows := []competingrisk.Subject{
		row(1, competingrisk.First), row(1, competingrisk.First), row(1, competingrisk.Second), row(1, competingrisk.Censor),
		row(2, competingrisk.First), row(2, competingrisk.First), row(2, competingrisk.Second), row(2, competingrisk.Censor),
		row(3, competingrisk.First), row(3, competingrisk.First), row(3, competingrisk.Second), row(3, competingrisk.Censor),
		row(4, competingrisk.First), row(4, competingrisk.Censor), row(5, competingrisk.Second), row(5, competingrisk.Censor),
	}
	ctx := context.Background()
	original, err := competingrisk.Estimate(ctx, rows, len(rows))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Swap only the absorbing cause codes; censor times and cohort identity remain unchanged.
	for i := range rows {
		switch rows[i].Cause {
		case competingrisk.First:
			rows[i].Cause = competingrisk.Second
		case competingrisk.Second:
			rows[i].Cause = competingrisk.First
		}
	}
	swapped, err := competingrisk.Estimate(ctx, rows, len(rows))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Reconcile the complete curve, including the exact group counts and survival.
	match := len(original.Points) == len(swapped.Points)
	if match {
		for i, p := range original.Points {
			q := swapped.Points[i]
			match = match && p.Time == q.Time && p.AtRisk == q.AtRisk && p.Censored == q.Censored && p.FirstCount == q.SecondCount && p.SecondCount == q.FirstCount && p.Survival == q.Survival && p.FirstCIF == q.SecondCIF && p.SecondCIF == q.FirstCIF
		}
	}
	p := original.Points[len(original.Points)-1]
	q := swapped.Points[len(swapped.Points)-1]
	fmt.Printf("groups=%d cause-swap-invariant=%t\n", len(original.Points), match)
	fmt.Printf("original first=%.4f second=%.4f; swapped first=%.4f second=%.4f\n", p.FirstCIF, p.SecondCIF, q.FirstCIF, q.SecondCIF)
	// Output:
	// groups=5 cause-swap-invariant=true
	// original first=0.5080 second=0.3492; swapped first=0.3492 second=0.5080
}
