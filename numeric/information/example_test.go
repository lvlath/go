// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information_test demonstrates operational discrete-shift diagnostics.
// Observations are engineered reproducible fixtures in realistic units, not
// historical market, patient, or customer records. No threshold is fitted here.
package information_test

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/numeric/information"
)

// exampleAvailability enumerates a fixed quote-quality dictionary.
// A zero-valued observation is missing, not a zero-valued price or feature.
const (
	exampleMissing = iota
	exampleInvalid
	exampleStale
	exampleReady
	exampleAvailabilityBins
)

// exampleQuote retains the scheduled slot even when no usable quote exists.
// Age is in milliseconds; spread is in integer ticks and may legitimately be zero.
type exampleQuote struct {
	recorded, usable   bool
	ageMS, spreadTicks int
}

// exampleQuoteStatus applies the same freshness and presence policy to each window.
// Time O(1), space O(1). The caller owns this domain classification, not information.
func exampleQuoteStatus(q exampleQuote, maxAgeMS int) int {
	if !q.recorded {
		return exampleMissing
	}
	if !q.usable {
		return exampleInvalid
	}
	if q.ageMS > maxAgeMS {
		return exampleStale
	}
	return exampleReady
}

// examplePercent reports a count's descriptive percentage for an admitted mass.
// It is a presentation helper, not a numerical input to JensenShannon.
func examplePercent(count, total uint64) float64 {
	return 100 * float64(count) / float64(total)
}

// ExampleJensenShannon_telemetry separates feed availability from feature drift.
// Scenario: operations compares a reference quote feed window with a later one
// after a gateway deployment. A missing record, unusable price, stale price and
// ready price must remain distinct; silently dropping unavailable slots biases
// the investigation. The first 16 schedule positions have the same slot classes.
// Process:
//   - Count every scheduled opportunity under a frozen 250 ms freshness policy.
//   - Compare availability across all 16 and 20 slots, with equal window weights.
//   - Compare spread buckets only at jointly ready aligned slot classes.
//   - Report both denominators, all availability contributions and feature JS.
//
// Use case: prioritize investigation of the ingestion path separately from the
// observed spread distribution. Neither comparison is an automatic alarm.
// Complexity: O(n+m+k) time and O(k) histogram space for fixed dictionaries.
func ExampleJensenShannon_telemetry() {
	const maxAgeMS = 250
	const spreadBins = 3
	// Scheduled records include missing quotes, invalid prices, and a valid zero spread.
	left := []exampleQuote{
		{}, {true, true, 40, 0}, {true, true, 65, 1}, {true, true, 85, 2},
		{true, false, 20, 0}, {true, true, 60, 1}, {true, true, 310, 3}, {true, true, 35, 1},
		{true, true, 40, 1}, {true, true, 45, 2}, {true, true, 70, 1}, {true, true, 90, 1},
		{true, true, 90, 2}, {true, true, 55, 1}, {true, true, 40, 0}, {true, true, 250, 2},
	}
	right := []exampleQuote{
		{}, {}, {true, true, 90, 1}, {true, true, 430, 3},
		{true, false, 60, 0}, {true, true, 370, 4}, {true, true, 90, 1}, {true, true, 480, 5},
		{}, {true, true, 100, 4}, {true, true, 380, 3}, {true, true, 95, 1},
		{true, true, 125, 2}, {true, true, 500, 6}, {true, true, 50, 0}, {true, true, 190, 4},
		{true, true, 180, 2}, {true, true, 190, 1}, {true, true, 220, 2}, {true, true, 250, 3},
	}
	// Count all scheduled slots, including the unmatched later suffix.
	a, b := make([]uint64, exampleAvailabilityBins), make([]uint64, exampleAvailabilityBins)
	for _, q := range left {
		a[exampleQuoteStatus(q, maxAgeMS)]++
	}
	for _, q := range right {
		b[exampleQuoteStatus(q, maxAgeMS)]++
	}
	ctx := context.Background()
	availability, err := information.JensenShannon(ctx, a, b, exampleAvailabilityBins)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("scheduled=%d/%d ready=%d/%d\n", availability.LeftTotal, availability.RightTotal, a[exampleReady], b[exampleReady])
	labels := [exampleAvailabilityBins]string{"missing", "invalid", "stale", "ready"}
	for i, label := range labels {
		v, ok := availability.Contribution(i)
		fmt.Printf("%s counts=%d/%d contribution=%.6f present=%t\n", label, a[i], b[i], v, ok)
	}
	// The contribution is unsigned. Pair its coordinate with normalized shares
	// to distinguish deteriorating freshness from a recovery.
	largest, peak, present := availability.MaxContribution()
	if !present {
		fmt.Println("missing availability maximum")
		return
	}
	fmt.Printf("availability JS=%.6f largest=%s contribution=%.6f share=%.1f%%->%.1f%%\n",
		availability.Nats, labels[largest], peak, examplePercent(a[largest], availability.LeftTotal), examplePercent(b[largest], availability.RightTotal))
	// Freeze spread edges at 0, 1-2, and >=3 ticks in both windows.
	bin := func(ticks int) int {
		if ticks == 0 {
			return 0
		}
		if ticks <= 2 {
			return 1
		}
		return 2
	}
	fa, fb := make([]uint64, spreadBins), make([]uint64, spreadBins)
	common := 0
	for i := 0; i < min(len(left), len(right)); i++ {
		// Only common ready slot classes contribute to this conditional comparison.
		if exampleQuoteStatus(left[i], maxAgeMS) != exampleReady || exampleQuoteStatus(right[i], maxAgeMS) != exampleReady {
			continue
		}
		fa[bin(left[i].spreadTicks)]++
		fb[bin(right[i].spreadTicks)]++
		common++
	}
	// Only a scalar is needed for this secondary report.
	feature, err := information.JensenShannonNats(ctx, fa, fb, spreadBins)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("joint-ready=%d of %d/%d spread-counts=%v -> %v JS=%.6f\n", common, len(left), len(right), fa, fb, feature)
	// Route the strongest availability symptom to the responsible team; do not
	// turn a descriptive metric or a small conditional cohort into an alarm.
	fmt.Printf("review=quote freshness; ready coverage=%.1f%%->%.1f%%\n", examplePercent(a[exampleReady], availability.LeftTotal), examplePercent(b[exampleReady], availability.RightTotal))
	// Output:
	// scheduled=16/20 ready=13/11
	// missing counts=1/3 contribution=0.009281 present=true
	// invalid counts=1/1 contribution=0.000348 present=true
	// stale counts=1/5 contribution=0.030116 present=true
	// ready counts=13/11 contribution=0.012723 present=true
	// availability JS=0.052468 largest=stale contribution=0.030116 share=6.2%->25.0%
	// joint-ready=6 of 16/20 spread-counts=[1 5 0] -> [1 3 2] JS=0.136580
	// review=quote freshness; ready coverage=81.2%->55.0%
}

// ExampleJensenShannon_saxWords audits a vibration-pattern vocabulary.
// Scenario: a pump monitoring service already encodes successive three-segment
// vibration windows as SAX words. A changed mix of stable/rising/high words can
// reveal a condition worth examining even when event volume changes. The encoder,
// scaling, breakpoints, segmentation, and vocabulary are frozen beforehand.
// Process: assign each window to a known word or an explicit other bin, compare
// distributions, and return the highest-contributing word to the inspection queue.
// Complexity: O((n+m)*k) here for the tiny explicit dictionary; JS is O(k).
func ExampleJensenShannon_saxWords() {
	const other = "other"
	dictionary := []string{"aab", "abc", "bba", "ccc", other}
	// Each token denotes one complete encoded observation window, not one symbol.
	leftWords := []string{"aab", "aab", "abc", "abc", "abc", "abc", "bba", "bba", "bba", "ccc", "ccc", "ccc", "abc", "abc", "abc", "abc"}
	rightWords := []string{"aab", "abc", "bba", "bba", "bba", "bba", "bba", "bba", "ccc", "ccc", "ccc", "ccc", "ccc", "ccc", "abc", "abc", "cba", "cab"}
	count := func(words []string) []uint64 {
		out := make([]uint64, len(dictionary))
		for _, word := range words {
			// The other coordinate is fixed before comparison; new words are not lost.
			index := len(dictionary) - 1
			for i, known := range dictionary[:index] {
				if word == known {
					index = i
					break
				}
			}
			out[index]++
		}
		return out
	}
	a, b := count(leftWords), count(rightWords)
	r, err := information.JensenShannon(context.Background(), a, b, len(dictionary))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("windows=%d/%d counts=%v -> %v\n", r.LeftTotal, r.RightTotal, a, b)
	for i, word := range dictionary {
		fmt.Printf("%s contribution=%.6f\n", word, r.Contributions[i])
	}
	largest, _, ok := r.MaxContribution()
	if !ok {
		fmt.Println("missing vocabulary maximum")
		return
	}
	fmt.Printf("JS=%.6f inspect=%s novel=%d/%d\n", r.Nats, dictionary[largest], b[len(dictionary)-1], r.RightTotal)
	// The highest-contributing word lost occupancy; the other bucket gained it.
	// Investigate both raw sensor windows and novel words without refitting SAX.
	fmt.Printf("inspect occupancy=%.1f%%->%.1f%%; retain novel windows for engineering review\n", examplePercent(a[largest], r.LeftTotal), examplePercent(b[largest], r.RightTotal))
	// Output:
	// windows=16/18 counts=[2 8 3 3 0] -> [1 3 6 6 2]
	// aab contribution=0.006853
	// abc contribution=0.043604
	// bba contribution=0.010346
	// ccc contribution=0.010346
	// other contribution=0.038508
	// JS=0.109657 inspect=abc novel=2/18
	// inspect occupancy=50.0%->16.7%; retain novel windows for engineering review
}

// ExampleJensenShannon_orderFlow compares a matching engine's message composition.
// Scenario: a venue reports more cancellations after a volatility burst. Compare
// event frequencies, not lots, while retaining executed lots as an independent
// operational quantity. A shift in message mix alone cannot establish illiquidity.
// Process: decode a fixed event dictionary, count messages and executed lots,
// compare the distributions, and report the highest contributor with raw counts.
// Complexity: O(n+m+k) time, O(k) space; no order book reconstruction is implied.
func ExampleJensenShannon_orderFlow() {
	const (
		add = iota
		cancel
		execute
		kinds
	)
	type event struct{ kind, lots int }
	// Each record is one already decoded message with its positive quantity in lots.
	left := []event{{add, 15}, {add, 20}, {execute, 5}, {add, 10}, {cancel, 8}, {execute, 7}, {add, 12}, {add, 6}, {cancel, 5}, {add, 18}, {execute, 9}, {add, 9}, {cancel, 11}, {add, 16}, {add, 22}, {execute, 10}}
	right := []event{{cancel, 15}, {cancel, 20}, {add, 8}, {cancel, 10}, {execute, 8}, {cancel, 12}, {cancel, 6}, {add, 9}, {execute, 11}, {cancel, 15}, {add, 7}, {cancel, 8}, {execute, 17}, {cancel, 5}, {cancel, 9}, {add, 14}}
	count := func(events []event) ([]uint64, int) {
		bins := make([]uint64, kinds)
		var executedLots int
		for _, e := range events {
			bins[e.kind]++
			if e.kind == execute {
				executedLots += e.lots
			}
		}
		return bins, executedLots
	}
	a, al := count(left)
	b, bl := count(right)
	r, err := information.JensenShannon(context.Background(), a, b, kinds)
	if err != nil {
		fmt.Println(err)
		return
	}
	names := [kinds]string{"add", "cancel", "execute"}
	fmt.Printf("messages=%v -> %v executed-lots=%d/%d\n", a, b, al, bl)
	for i, name := range names {
		v, ok := r.Contribution(i)
		fmt.Printf("%s contribution=%.6f present=%t\n", name, v, ok)
	}
	largest, _, ok := r.MaxContribution()
	if !ok {
		fmt.Println("missing order-flow maximum")
		return
	}
	fmt.Printf("JS=%.6f inspect=%s\n", r.Nats, names[largest])
	// Message occupancy and executed size are different measures. Keep both.
	fmt.Printf("cancel share=%.1f%%->%.1f%% executed lots/message=%.2f->%.2f\n",
		examplePercent(a[cancel], r.LeftTotal), examplePercent(b[cancel], r.RightTotal), float64(al)/float64(a[execute]), float64(bl)/float64(b[execute]))
	fmt.Println("review=cancel traffic and book continuity; no inferred fill probability")
	// Output:
	// messages=[9 3 4] -> [4 9 3] executed-lots=31/36
	// add contribution=0.030837 present=true
	// cancel contribution=0.049055 present=true
	// execute contribution=0.002240 present=true
	// JS=0.082131 inspect=cancel
	// cancel share=18.8%->56.2% executed lots/message=7.75->12.00
	// review=cancel traffic and book continuity; no inferred fill probability
}

// ExampleJensenShannon_coarsening exposes a hidden shift in incident reporting.
// Scenario: a laboratory dashboard groups instrument and transport failures as
// infrastructure, and validation and labeling failures as workflow. The grouped
// counts can remain unchanged although the incident mix changes substantially.
// Process: count 16 incident records per window, compare four original categories,
// aggregate both with the identical fixed mapping, and inspect information loss.
// Complexity: O(n+m+k) time, O(k) space; grouping is a caller-owned operation.
func ExampleJensenShannon_coarsening() {
	const (
		instrument = iota
		transport
		validation
		labeling
		categories
	)
	leftEvents := []int{instrument, instrument, instrument, instrument, instrument, instrument, transport, transport, validation, validation, validation, validation, labeling, labeling, labeling, labeling}
	rightEvents := []int{instrument, instrument, transport, transport, transport, transport, transport, transport, validation, validation, labeling, labeling, labeling, labeling, labeling, labeling}
	count := func(events []int) []uint64 {
		h := make([]uint64, categories)
		for _, v := range events {
			h[v]++
		}
		return h
	}
	a, b := count(leftEvents), count(rightEvents)
	ctx := context.Background()
	fine, err := information.JensenShannon(ctx, a, b, categories)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Preserve the same category mapping and all original mass on both sides.
	ca := []uint64{a[instrument] + a[transport], a[validation] + a[labeling]}
	cb := []uint64{b[instrument] + b[transport], b[validation] + b[labeling]}
	coarse, err := information.JensenShannon(ctx, ca, cb, len(ca))
	if err != nil {
		fmt.Println(err)
		return
	}
	names := [categories]string{"instrument", "transport", "validation", "labeling"}
	fmt.Printf("incidents=%v -> %v largest=%s\n", a, b, names[fine.MaxIndex])
	fmt.Printf("grouped=%v -> %v fine=%.6f coarse=%.6f\n", ca, cb, fine.Nats, coarse.Nats)
	v, ok := coarse.Contribution(0)
	_, absent := coarse.Contribution(len(ca))
	fmt.Printf("defined-zero=%t absent=%t nonincreasing=%t\n", ok && math.Float64bits(v) == 0, !absent, coarse.Nats <= fine.Nats)
	// The grouped dashboard would miss a shift from instruments to transport.
	// Keep the original incident dictionary as the actionable drill-down layer.
	fmt.Printf("transport share=%.1f%%->%.1f%%; retain fine incident taxonomy\n", examplePercent(a[transport], fine.LeftTotal), examplePercent(b[transport], fine.RightTotal))
	// Output:
	// incidents=[6 2 4 4] -> [2 6 2 6] largest=instrument
	// grouped=[8 8] -> [8 8] fine=0.082317 coarse=0.000000
	// defined-zero=true absent=true nonincreasing=true
	// transport share=12.5%->37.5%; retain fine incident taxonomy
}

// ExampleJensenShannon_calibration distinguishes probability occupancy from outcomes.
// Scenario: a frozen model predicts next-shift equipment failure. Compare two
// fully matured audit windows over identical probability bins, including exact
// zero and one. The joint (score-bin, outcome) histogram highlights where the
// mix of realized events changed; Brier loss is an independent accuracy metric.
// Process: count score occupancy and paired outcomes, calculate two divergences,
// then report Brier losses and the largest joint contributor for follow-up.
// Complexity: O(n+m+k) time and O(k) histogram space. No model or threshold is fitted.
func ExampleJensenShannon_calibration() {
	const bins = 4
	const outcomes = 2
	type prediction struct {
		p        float64
		occurred bool
	}
	// Each audit retains independent occupancy and outcome counts, sums of
	// probabilities and one Brier loss numerator for the same matured rows.
	type audit struct {
		occupancy      [bins]uint64
		joint          [bins * outcomes]uint64
		probabilitySum [bins]float64
		brier          float64
	}
	// Every row is a previously frozen probability paired with a matured target.
	left := []prediction{{0, false}, {0, false}, {.05, false}, {.1, false}, {.12, false}, {.18, false}, {.2, true}, {.23, false}, {.35, false}, {.4, true}, {.45, false}, {.51, true}, {.6, true}, {.72, false}, {.8, true}, {1, true}}
	right := []prediction{{0, true}, {.1, false}, {.26, true}, {.3, false}, {.35, true}, {.4, true}, {.52, true}, {.55, false}, {.6, true}, {.65, false}, {.7, false}, {.75, true}, {.8, false}, {.85, true}, {.95, false}, {1, true}}
	count := func(rows []prediction) audit {
		var out audit
		for _, row := range rows {
			// The final interval includes one; zero belongs to the first interval.
			index := min(int(row.p*bins), bins-1)
			actual := 0
			if row.occurred {
				actual = 1
			}
			out.occupancy[index]++
			out.joint[index*outcomes+actual]++
			out.probabilitySum[index] += row.p
			delta := row.p - float64(actual)
			out.brier += delta * delta
		}
		out.brier /= float64(len(rows)) // Both fixture windows contain matured observations.
		return out
	}
	a, b := count(left), count(right)
	ctx := context.Background()
	score, err := information.JensenShannon(ctx, a.occupancy[:], b.occupancy[:], bins)
	if err != nil {
		fmt.Println(err)
		return
	}
	joint, err := information.JensenShannon(ctx, a.joint[:], b.joint[:], bins*outcomes)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("matured=%d/%d score-counts=%v -> %v JS=%.6f\n", score.LeftTotal, score.RightTotal, a.occupancy, b.occupancy, score.Nats)
	fmt.Printf("joint-counts=%v -> %v JS=%.6f\n", a.joint, b.joint, joint.Nats)
	fmt.Printf("Brier=%.6f -> %.6f largest-bin=%d outcome=%d\n", a.brier, b.brier, joint.MaxIndex/outcomes, joint.MaxIndex%outcomes)
	// Reliability is a separate quantity: compare the average probability against
	// the observed event rate in each occupied bin, retaining its denominator.
	fmt.Println("bin left(count/mean/rate) right(count/mean/rate)")
	for i := 0; i < bins; i++ {
		// These engineered windows populate every bin. General callers must mark
		// an empty bin undefined rather than dividing by zero.
		if a.occupancy[i] == 0 || b.occupancy[i] == 0 {
			fmt.Printf("%d undefined comparison: occupancy=%d/%d\n", i, a.occupancy[i], b.occupancy[i])
			continue
		}
		ln, rn := float64(a.occupancy[i]), float64(b.occupancy[i])
		fmt.Printf("%d %d/%.3f/%.3f %d/%.3f/%.3f\n", i,
			a.occupancy[i], a.probabilitySum[i]/ln, float64(a.joint[i*outcomes+1])/ln,
			b.occupancy[i], b.probabilitySum[i]/rn, float64(b.joint[i*outcomes+1])/rn)
	}
	fmt.Println("review reliability by bin; do not retrain from JS alone")
	// Output:
	// matured=16/16 score-counts=[8 3 3 2] -> [2 4 5 5] JS=0.091123
	// joint-counts=[7 1 2 1 1 2 0 2] -> [1 1 1 3 3 2 2 3] JS=0.163574
	// Brier=0.149731 -> 0.353937 largest-bin=0 outcome=0
	// bin left(count/mean/rate) right(count/mean/rate)
	// 0 8/0.110/0.125 2/0.050/0.500
	// 1 3/0.400/0.333 4/0.328/0.750
	// 2 3/0.610/0.667 5/0.604/0.400
	// 3 2/0.900/1.000 5/0.870/0.600
	// review reliability by bin; do not retrain from JS alone
}
