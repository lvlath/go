// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal_test demonstrates calibration of already-issued regression forecasts.
// Fixtures are engineered operational records in explicit physical units, not empirical studies.
// AI-Hints: each policy is fixed before evaluation; a successful calibration does not certify safety.
package conformal_test

import (
	"context"
	"fmt"
	"slices"

	"github.com/lvlath/go/ml/conformal"
)

// ExampleFit_coldChainTemperature demonstrates point calibration for refrigerated logistics.
//
// Scenario:
//   - A frozen thermal model forecasts the air temperature at the next inspection checkpoint.
//   - Twelve prior checkpoints have both issued forecasts and mature sensor readings in Celsius.
//   - The operations desk uses an illustrative 8 C inspection threshold fixed before evaluation;
//     an interval crossing it requests inspection rather than certifying product safety.
//
// Process:
//   - Convert paired forecasts and readings into closed point intervals.
//   - Calibrate at alpha=1/4 and publish bounds on four subsequent forecasts before their readings.
//   - Count closed-bound coverage on the mature readings and review upper-endpoint exceedances.
//
// The records are deterministic synthetic measurements; actual cold-chain acceptance depends on
// product-specific rules, instrumentation, exposure duration and independent safety procedures.
func ExampleFit_coldChainTemperature() {
	ctx := context.Background()
	const inspectionLimit = 8.0
	// All values are Celsius; each observed value belongs to the forecast at the same index.
	predicted := [...]float64{4.5, 5, 5.5, 4, 6, 5.5, 6.5, 4.5, 5, 6, 5.5, 4}
	observed := [...]float64{4, 5.5, 6.5, 3, 6.5, 5, 7.5, 6, 4.5, 4.5, 5.5, 6}
	calibration := make([]conformal.Example, len(predicted))
	for i, p := range predicted {
		calibration[i] = conformal.Example{Base: conformal.Bounds{Lower: p, Upper: p}, Target: observed[i]}
	}
	policy := conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 4}, MaxRows: 32}
	fit, err := conformal.Fit(ctx, calibration, policy)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	if !fit.Finite {
		fmt.Println("inspection: calibration unavailable")
		return
	}
	fmt.Printf("cold-chain n=%d rank=%d radius=%.1f C below=%d equal=%d\n", fit.Count, fit.Rank, fit.Radius, fit.Below, fit.Equal)

	// Issue and freeze the four forecasts as a batch, before reading their inspection outcomes.
	future := []conformal.Bounds{{Lower: 5, Upper: 5}, {Lower: 6.5, Upper: 6.5}, {Lower: 7, Upper: 7}, {Lower: 4, Upper: 4}}
	intervals, err := conformal.Apply(ctx, fit.Model, future)
	if err != nil {
		fmt.Println("apply:", err)
		return
	}
	// Only the scoring stage consumes the delayed sensor readings.
	readings := [...]float64{6, 8, 9, 3.5}
	covered, inspections := 0, 0
	for i, y := range readings {
		b, ok := intervals.At(i)
		if !ok {
			fmt.Println("missing interval")
			return
		}
		inside := b.Lower <= y && y <= b.Upper
		if inside {
			covered++
		}
		review := b.Upper >= inspectionLimit
		if review {
			inspections++
		}
		fmt.Printf("checkpoint=%d interval=[%.1f,%.1f] C actual=%.1f covered=%t inspect=%t\n", i+1, b.Lower, b.Upper, y, inside, review)
	}
	fmt.Printf("observed coverage=%d/%d inspections=%d/%d\n", covered, len(readings), inspections, len(readings))

	// Output:
	// cold-chain n=12 rank=10 radius=1.5 C below=9 equal=2
	// checkpoint=1 interval=[3.5,6.5] C actual=6.0 covered=true inspect=false
	// checkpoint=2 interval=[5.0,8.0] C actual=8.0 covered=true inspect=true
	// checkpoint=3 interval=[5.5,8.5] C actual=9.0 covered=false inspect=true
	// checkpoint=4 interval=[2.5,5.5] C actual=3.5 covered=true inspect=false
	// observed coverage=3/4 inspections=2/4
}

// ExampleFit_deliveryWindows shows conservative calibration of an existing quantile regressor.
//
// Scenario:
//   - A dispatch service already predicts route-specific delivery windows in minutes.
//   - Its twelve held-out deliveries all finish inside their original windows.
//   - The existing windows encode traffic uncertainty and must never be contracted merely
//     because this small calibration cohort happens to fit comfortably inside them.
//
// Process:
//   - Fit nonnegative distance scores on the twelve paired windows and delivery durations.
//   - Apply the resulting radius to two new route forecasts, preserving their different widths.
//   - Compare the unchanged upper endpoints to a predeclared staffing cutoff of 60 minutes.
//
// These are engineered records, not a claim about the service level of any actual courier.
func ExampleFit_deliveryWindows() {
	ctx := context.Background()
	const staffingCutoff = 60.0
	// Each row contains the lower/upper forecast and subsequently observed travel duration.
	records := [][3]float64{
		{22, 38, 30}, {30, 50, 41}, {18, 34, 20}, {40, 65, 58},
		{35, 55, 47}, {26, 44, 33}, {42, 74, 61}, {25, 45, 39},
		{15, 30, 15}, {50, 80, 80}, {34, 58, 52}, {28, 46, 37},
	}
	rows := make([]conformal.Example, len(records))
	for i, r := range records {
		rows[i] = conformal.Example{Base: conformal.Bounds{Lower: r[0], Upper: r[1]}, Target: r[2]}
	}
	fit, err := conformal.Fit(ctx, rows, conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 10}, MaxRows: 24})
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	fmt.Printf("delivery n=%d rank=%d finite=%t radius=%.0f min zero-ties=%d\n", fit.Count, fit.Rank, fit.Finite, fit.Radius, fit.Equal)
	for i, base := range []conformal.Bounds{{Lower: 31, Upper: 53}, {Lower: 48, Upper: 76}} {
		b, ok, err := conformal.ApplyOne(ctx, fit.Model, base)
		if err != nil || !ok {
			fmt.Println("unavailable delivery window:", err)
			return
		}
		fmt.Printf("route=%d unchanged=%t window=[%.0f,%.0f] min reserve-staff=%t\n", i+1, b == base, b.Lower, b.Upper, b.Upper > staffingCutoff)
	}

	// Output:
	// delivery n=12 rank=12 finite=true radius=0 min zero-ties=12
	// route=1 unchanged=true window=[31,53] min reserve-staff=false
	// route=2 unchanged=true window=[48,76] min reserve-staff=true
}

// ExampleFit_rareErrorLevel demonstrates acquisition planning and explicit abstention.
//
// Scenario:
//   - A utility forecasts backup-generator startup time, with a strict illustrative error
//     level of 1/100. A pilot contains only sixteen completed startup drills.
//   - The operator must not confuse the largest observed residual with a certified 99 percent
//     marginal interval. Existing backup procedures remain active when the model abstains.
//
// Process:
//   - Preview the rank before acquiring more data, comparing 16 and 99 observations.
//   - Fit the actual pilot sample to retain valid unavailable-state diagnostics.
//   - Attempt to apply to two issued forecasts and demonstrate that no interval is materialized.
//
// Startup durations are engineered seconds; this example does not approve an emergency system.
func ExampleFit_rareErrorLevel() {
	ctx := context.Background()
	policy := conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 100}, MaxRows: 120}
	// Each pair is the already-issued estimate and observed startup duration in seconds.
	pilot := [][2]float64{{18, 19}, {20, 21}, {19, 22}, {21, 20}, {22, 25}, {19, 18}, {23, 24}, {20, 20}, {24, 28}, {21, 21}, {20, 19}, {22, 24}, {18, 17}, {23, 25}, {19, 20}, {21, 26}}
	for _, count := range []int{len(pilot), 99} {
		rank, err := policy.Rank(count)
		if err != nil {
			fmt.Println("preflight:", err)
			return
		}
		fmt.Printf("planned n=%d rank=%d attainable=%t\n", count, rank, rank <= count)
	}
	rows := make([]conformal.Example, len(pilot))
	for i, record := range pilot {
		rows[i] = conformal.Example{Base: conformal.Bounds{Lower: record[0], Upper: record[0]}, Target: record[1]}
	}
	fit, err := conformal.Fit(ctx, rows, policy)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}
	fmt.Printf("pilot n=%d rank=%d finite=%t below=%d equal=%d radius-active=%t\n", fit.Count, fit.Rank, fit.Finite, fit.Below, fit.Equal, fit.Finite)
	out, err := conformal.Apply(ctx, fit.Model, []conformal.Bounds{{Lower: 19, Upper: 19}, {Lower: 21, Upper: 24}})
	if err != nil {
		fmt.Println("apply:", err)
		return
	}
	_, ok := out.At(0)
	fmt.Printf("requests=%d materialized=%d nil-buffer=%t first-available=%t\n", out.Count, len(out.Intervals), out.Intervals == nil, ok)
	if !out.Finite {
		fmt.Println("decision=withhold model-based authorization; retain independent backup procedure")
	}

	// Output:
	// planned n=16 rank=17 attainable=false
	// planned n=99 rank=99 attainable=true
	// pilot n=16 rank=17 finite=false below=16 equal=0 radius-active=false
	// requests=2 materialized=0 nil-buffer=true first-available=false
	// decision=withhold model-based authorization; retain independent backup procedure
}

// ExampleApply_delayedMeterLabels demonstrates chronology, missing labels and regime shift.
//
// Scenario:
//   - An energy desk forecasts next-hour consumption in kWh for one building.
//   - Sixteen calibration forecasts exist; only twelve final meter records arrived by the cut.
//   - The subsequent test interval has a load increase. Late/missing measurements cannot be
//     encoded as zeros or used to change the previous fitted radius or issued predictions.
//
// Process:
//   - Compact only mature calibration records using explicit readiness, retaining missing counts.
//   - Freeze the fitted radius and six holdout intervals; score the four available test labels.
//   - Change one future label and show that only retrospective coverage can change.
//
// Records are synthetic; low coverage under shift is diagnostic, not a license to adapt alpha online.
func ExampleApply_delayedMeterLabels() {
	ctx := context.Background()
	// Availability is established independently of the numeric target field.
	type meterRecord struct {
		prediction, target float64
		ready              bool
	}
	calibration := []meterRecord{
		{20, 21, true}, {22, 20, true}, {24, 25, true}, {23, 0, false},
		{25, 24, true}, {26, 28, true}, {25, 26, true}, {23, 0, false},
		{22, 22, true}, {21, 20, true}, {23, 25, true}, {24, 0, false},
		{24, 24, true}, {26, 23, true}, {25, 27, true}, {27, 0, false},
	}
	mature := make([]conformal.Example, 0, len(calibration))
	for _, row := range calibration {
		if row.ready {
			mature = append(mature, conformal.Example{Base: conformal.Bounds{Lower: row.prediction, Upper: row.prediction}, Target: row.target})
		}
	}
	policy := conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 5}, MaxRows: 32}
	fit, err := conformal.Fit(ctx, mature, policy)
	if err != nil || !fit.Finite {
		fmt.Println("fit unavailable:", err)
		return
	}
	fmt.Printf("meter calibration=%d/%d missing=%d rank=%d radius=%.0f kWh\n", fit.Count, len(calibration), len(calibration)-fit.Count, fit.Rank, fit.Radius)
	// All forecasts are issued before any of the following labels are joined.
	forecasts := []conformal.Bounds{{Lower: 24, Upper: 24}, {Lower: 25, Upper: 25}, {Lower: 26, Upper: 26}, {Lower: 27, Upper: 27}, {Lower: 28, Upper: 28}, {Lower: 29, Upper: 29}}
	out, err := conformal.Apply(ctx, fit.Model, forecasts)
	if err != nil || !out.Finite {
		fmt.Println("apply unavailable:", err)
		return
	}
	frozen := slices.Clone(out.Intervals)
	labels := []meterRecord{{target: 25, ready: true}, {target: 29, ready: true}, {target: 0, ready: false}, {target: 28, ready: true}, {target: 34, ready: true}, {target: 0, ready: false}}
	// Join on the fixed original index and report the denominator separately.
	score := func() (covered, known int) {
		for i, row := range labels {
			if !row.ready {
				continue
			}
			known++
			b := frozen[i]
			if b.Lower <= row.target && row.target <= b.Upper {
				covered++
			}
		}
		return covered, known
	}
	covered, known := score()
	fmt.Printf("held-out coverage=%d/%d unresolved=%d width=%.0f kWh\n", covered, known, len(labels)-known, frozen[0].Upper-frozen[0].Lower)
	// Simulate a later outcome revision; replay only the frozen calibration cohort.
	labels[1].target = 26
	replay, err := conformal.Fit(ctx, mature, policy)
	if err != nil {
		fmt.Println("replay:", err)
		return
	}
	again, err := conformal.Apply(ctx, replay.Model, forecasts)
	if err != nil {
		fmt.Println("replay apply:", err)
		return
	}
	covered, known = score()
	fmt.Printf("revised coverage=%d/%d radius-unchanged=%t intervals-unchanged=%t\n", covered, known, replay.Radius == fit.Radius, slices.Equal(frozen, again.Intervals))

	// Output:
	// meter calibration=12/16 missing=4 rank=11 radius=2 kWh
	// held-out coverage=2/4 unresolved=2 width=4 kWh
	// revised coverage=3/4 radius-unchanged=true intervals-unchanged=true
}

// ExampleFit_inventoryTies demonstrates finite-sample tie evidence for integer demand forecasts.
//
// Scenario:
//   - A parts warehouse predicts daily demand using a frozen model; both forecast and
//     observed demand are counted in units. Stock planning is performed for the next shift.
//   - Demand is discrete, so multiple calibration errors equal the selected radius.
//   - The planner must preserve the entire tie block, not interpolate between sorted scores.
//
// Process:
//   - Calibrate sixteen paired demand forecasts at alpha=1/4.
//   - Read Below and Equal to explain the exact rank evidence.
//   - Apply the model to three forecasts and compare upper bounds with fixed available stock.
//
// A reserve request is an illustrative downstream action, not a probabilistic stockout guarantee.
func ExampleFit_inventoryTies() {
	ctx := context.Background()
	// Each row is a frozen demand estimate and its mature unit count for a prior shift.
	pairs := [][2]float64{{40, 40}, {43, 42}, {42, 44}, {45, 42}, {46, 46}, {42, 43}, {48, 46}, {50, 52}, {47, 49}, {44, 42}, {41, 43}, {45, 43}, {48, 52}, {50, 45}, {49, 49}, {46, 45}}
	rows := make([]conformal.Example, len(pairs))
	for i, record := range pairs {
		rows[i] = conformal.Example{Base: conformal.Bounds{Lower: record[0], Upper: record[0]}, Target: record[1]}
	}
	fit, err := conformal.Fit(ctx, rows, conformal.Plan{Alpha: conformal.Fraction{Num: 1, Den: 4}, MaxRows: 32})
	if err != nil || !fit.Finite {
		fmt.Println("fit unavailable:", err)
		return
	}
	fmt.Printf("inventory n=%d rank=%d radius=%.0f units below=%d equal=%d tie-range=[%d,%d]\n", fit.Count, fit.Rank, fit.Radius, fit.Below, fit.Equal, fit.Below+1, fit.Below+fit.Equal)
	// Forecasts and available stock for the next shift are fixed at issue time.
	for i, item := range [][2]float64{{45, 50}, {49, 50}, {52, 53}} {
		b, ok, err := conformal.ApplyPoint(ctx, fit.Model, item[0])
		if err != nil || !ok {
			fmt.Println("interval unavailable:", err)
			return
		}
		reserve := max(0, b.Upper-item[1])
		fmt.Printf("part=%d demand=[%.0f,%.0f] stock=%.0f reserve=%.0f units\n", i+1, b.Lower, b.Upper, item[1], reserve)
	}

	// Output:
	// inventory n=16 rank=13 radius=2 units below=6 equal=7 tie-range=[7,13]
	// part=1 demand=[43,47] stock=50 reserve=0 units
	// part=2 demand=[47,51] stock=50 reserve=1 units
	// part=3 demand=[50,54] stock=53 reserve=1 units
}
