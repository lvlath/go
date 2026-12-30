// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence_test demonstrates causal evidence ledgers in operational research.
// All fixtures are engineered, not claimed historical observations or investment advice.
package divergence_test

import (
	"context"
	"fmt"

	"github.com/lvlath/go/indicators/divergence"
	"github.com/lvlath/go/timeseries/pivots"
)

// ExampleMatch_weakeningMomentum demonstrates a risk research desk auditing higher highs.
//
// Scenario:
//   - Twelve successive confirmed high anchors in a liquid instrument are priced in USD.
//   - The separately confirmed momentum oscillator is measured in points; its highs weaken
//     during several price advances, but not every advance clears both amplitude thresholds.
//   - The desk needs immutable evidence and coverage, not a sell instruction.
//
// Process:
//   - Build price and momentum extrema with independent mathematical confirmations and deliveries.
//   - Match backward by at most one row; require more than USD 1 and two oscillator points.
//   - Consume the first witness and the last publication, retaining the denominator for evaluation.
//
// Complexity: O(p+f) time, O(min(p,f)) result capacity; no historical suffix is searched.
func ExampleMatch_weakeningMomentum() {
	p, f := episode(pivots.Peak, 20,
		[]float64{100, 104, 107, 106, 110, 115, 116, 120, 122, 121, 125, 129},
		[]float64{82, 78, 75, 77, 74, 69, 65, 63, 59, 61, 58, 55})
	o := divergence.Options{MaxLag: 1, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 24}
	r, err := divergence.Match(context.Background(), p, f, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("risk replay: pairs=%d/%d misses=%d witnesses=%d\n", len(r.Pairs), len(p), r.Unmatched, len(r.Events))
	first, ok := r.At(0)
	if !ok {
		fmt.Println("no witness")
		return
	}
	fmt.Printf("first bearish=%t price %.0f->%.0f momentum %.0f->%.0f publish=%d\n", first.Kind == divergence.Bearish, first.First.Price.Pivot.Value, first.Second.Price.Pivot.Value, first.First.Feature.Pivot.Value, first.Second.Feature.Pivot.Value, first.KnownAt)
	// Reuse the complete result; no second matching pass is necessary.
	last, ok := r.LatestEvent()
	if !ok {
		fmt.Println("no last witness")
		return
	}
	fmt.Printf("last price row=%d publication=%d\n", last.Second.Price.Pivot.Index, last.KnownAt)
	// Output:
	// risk replay: pairs=12/12 misses=0 witnesses=7
	// first bearish=true price 100->104 momentum 82->78 publish=26
	// last price row=64 publication=66
}

// ExampleMatchLatestEvent_recoveringSpreadFlow demonstrates a historical alert lookup.
//
// Scenario:
//   - A cross-venue spread in basis points becomes increasingly negative across twelve troughs.
//   - A signed flow indicator (normalized units) recovers, suggesting a candidate for investigation.
//   - The latest evidence is useful for an operator dashboard only if its publication is recent.
//
// Process:
//   - Keep negative prices and explicit delivery times; no percentage normalization is applied.
//   - Project the last geometric event from the complete validated batch.
//   - Compute age from the current admitted cutoff; the caller owns the freshness rule.
//
// Complexity: O(p+f) including the complete canonical ledger; O(1) final projection.
func ExampleMatchLatestEvent_recoveringSpreadFlow() {
	p, f := episode(pivots.Trough, 100,
		[]float64{-12, -16, -19, -18, -22, -27, -28, -32, -34, -33, -37, -41},
		[]float64{18, 22, 25, 23, 26, 31, 35, 37, 41, 39, 42, 44})
	o := divergence.Options{MaxLag: 1, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 24}
	e, ok, err := divergence.MatchLatestEvent(context.Background(), p, f, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if !ok {
		fmt.Println("no evidence")
		return
	}
	cut := p[len(p)-1].AvailableAt
	const freshnessRows int64 = 3
	fmt.Printf("spread replay: bullish=%t spread %.0f->%.0f flow %.0f->%.0f\n", e.Kind == divergence.Bullish, e.First.Price.Pivot.Value, e.Second.Price.Pivot.Value, e.First.Feature.Pivot.Value, e.Second.Feature.Pivot.Value)
	fmt.Printf("known=%d cutoff=%d age=%d fresh=%t\n", e.KnownAt, cut, cut-e.KnownAt, cut-e.KnownAt <= freshnessRows)
	// Output:
	// spread replay: bullish=true spread -33->-37 flow 39->42
	// known=142 cutoff=146 age=4 fresh=false
}

// ExampleMatch_delayedFeatureFeed demonstrates a delayed publication replay.
//
// Scenario:
//   - An exchange and a separately calculated liquidity feature publish twelve high anchors.
//   - Two feature calculations miss the price decision watermark by one row.
//   - A retrospective backfill would overstate the number of usable confirmations.
//
// Process:
//   - Compare the same engineered values and indices with timely and delayed deliveries.
//   - Report lost matches and lost witnesses; inspect the first gap's actual delivery times.
//   - Preserve the delayed input for replay without changing its historical availability.
//
// Complexity: two O(p+f) calls, independent results; no data mutation during either call.
func ExampleMatch_delayedFeatureFeed() {
	p, f := episode(pivots.Peak, 200,
		[]float64{300, 303, 306, 309, 312, 315, 318, 321, 324, 327, 330, 333},
		[]float64{90, 86, 82, 78, 74, 70, 66, 62, 58, 54, 50, 46})
	o := divergence.Options{MaxLag: 1, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 24}
	ctx := context.Background()
	timely, err := divergence.Match(ctx, p, f, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Preserve the timely source ledger as a separate scenario revision. Change
	// only actual delivery in the copied feed, not mathematical confirmation.
	const firstLate, secondLate = 3, 7
	delayed := append([]divergence.Point(nil), f...)
	delayed[firstLate].AvailableAt = p[firstLate].AvailableAt + 1
	delayed[secondLate].AvailableAt = p[secondLate].AvailableAt + 1
	late, err := divergence.Match(ctx, p, delayed, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("timely pairs=%d witnesses=%d; delayed pairs=%d witnesses=%d misses=%d\n", len(timely.Pairs), len(timely.Events), len(late.Pairs), len(late.Events), late.Unmatched)
	fmt.Printf("missed cutoff=%d feature arrived=%d confirmation=%d\n", p[firstLate].AvailableAt, delayed[firstLate].AvailableAt, delayed[firstLate].Pivot.KnownAt)
	fmt.Printf("coverage=%.1f%% lost witnesses=%d\n", 100*float64(len(late.Pairs))/float64(len(p)), len(timely.Events)-len(late.Events))
	// Output:
	// timely pairs=12 witnesses=11; delayed pairs=10 witnesses=7 misses=2
	// missed cutoff=214 feature arrived=215 confirmation=212
	// coverage=83.3% lost witnesses=4
}

// ExampleMatchEvents_thresholdAudit demonstrates two preregistered amplitude policies.
//
// Scenario:
//   - A commodity monitoring pipeline studies twelve confirmed price highs and a demand proxy.
//   - The review compares an inclusive-of-small-moves diagnostic (strictly nonzero changes)
//     against a stricter operational amplitude rule on the same evidence opportunities.
//   - Neither variant is selected using realized future outcomes.
//
// Process:
//   - Retain identical lag, span, budget, input rows and confirmation delays.
//   - Project event ledgers under two explicit thresholds and report the surviving cutoffs.
//   - The complete Match result would be required if match coverage were not already known.
//
// Complexity: O(p+f) per policy, including canonical pair materialization.
func ExampleMatchEvents_thresholdAudit() {
	p, f := episode(pivots.Peak, 40,
		[]float64{200, 201, 203, 207, 210, 211, 216, 218, 217, 220, 225, 228},
		[]float64{70, 69, 66, 62, 59, 58, 55, 53, 54, 52, 47, 44})
	loose := divergence.Options{MaxLag: 1, MaxSpan: 8, MaxPoints: 24}
	tight := loose
	tight.MinPriceMove = 3
	tight.MinFeatureMove = 3
	ctx := context.Background()
	a, err := divergence.MatchEvents(ctx, p, f, loose)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	b, err := divergence.MatchEvents(ctx, p, f, tight)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("threshold audit: zero=%d strict=%d\n", len(a), len(b))
	for _, e := range b {
		fmt.Printf("cut=%d price move=%.0f feature move=%.0f\n", e.KnownAt, e.Second.Price.Pivot.Value-e.First.Price.Pivot.Value, e.Second.Feature.Pivot.Value-e.First.Feature.Pivot.Value)
	}
	// Output:
	// threshold audit: zero=10 strict=2
	// cut=54 price move=4 feature move=-4
	// cut=82 price move=5 feature move=-5
}

// ExampleMatch_sessionBoundary demonstrates an operational outage with original coordinates.
//
// Scenario:
//   - Two valid stretches of a price and inventory-pressure feed contain six confirmed
//     high relations each; an outage between them invalidates cross-session adjacency.
//   - A long MaxSpan is used deliberately to show that span is not a continuity detector.
//   - The caller starts a new Match call after the outage, rather than compacting the grid.
//
// Process:
//   - Keep the original source coordinates (300..320 and 400..420).
//   - Evaluate each stretch independently and consume its first permissible evidence.
//   - Preserve session provenance outside the library; aggregate only diagnostic counts.
//
// Complexity: O(p+f) across disjoint sessions, O(min(p,f)) capacity per call.
func ExampleMatch_sessionBoundary() {
	p1, f1 := episode(pivots.Peak, 300, []float64{60, 63, 66, 69, 72, 75}, []float64{50, 46, 42, 38, 34, 30})
	p2, f2 := episode(pivots.Peak, 400, []float64{79, 82, 85, 88, 91, 94}, []float64{27, 23, 19, 15, 11, 7})
	o := divergence.Options{MaxLag: 1, MaxSpan: 200, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 24}
	ctx := context.Background()
	a, err := divergence.Match(ctx, p1, f1, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	b, err := divergence.Match(ctx, p2, f2, o)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	first, ok := b.At(0)
	if !ok {
		fmt.Println("no post-outage witness")
		return
	}
	fmt.Printf("sessions=2 pairs=%d witnesses=%d misses=%d\n", len(a.Pairs)+len(b.Pairs), len(a.Events)+len(b.Events), a.Unmatched+b.Unmatched)
	fmt.Printf("before outage last row=%d; new session first row=%d\n", a.Pairs[len(a.Pairs)-1].Price.Pivot.Index, b.Pairs[0].Price.Pivot.Index)
	fmt.Printf("post-outage first witness anchors=%d,%d known=%d\n", first.First.Price.Pivot.Index, first.Second.Price.Pivot.Index, first.KnownAt)
	// Output:
	// sessions=2 pairs=12 witnesses=10 misses=0
	// before outage last row=320; new session first row=400
	// post-outage first witness anchors=400,404 known=406
}

// ExampleMatch_batchedVenuePublication demonstrates an auditable close-of-group monitor.
//
// Scenario:
//   - A research service receives confirmed price and normalized order-flow extrema
//     from separate feeds. A delivery group can contain both a high and a low; its
//     close is the first decision watermark at which all those records are visible.
//   - The observation grid is the original bar grid. Irregular extremum spacing and
//     differing feature lags are normal, not missing source rows. Values below are
//     engineered, in quote units and signed pressure points, not market history.
//   - The operator compares exact-row matching with a preregistered two-row left
//     lag; it reports coverage before interpreting any geometric evidence.
//
// Process:
//   - Retain fourteen explicit price/feature relations, confirmation and actual delivery.
//   - Compare two explicit lag policies on the same uninterrupted session and units.
//   - Consume every event in the first complete delivery group; LatestEvent is only a
//     last-entry convenience and must not replace a complete publication ledger.
//
// Complexity:
//   - Two Match calls take O(p+f) each; one O(e) event pass reports the group.
func ExampleMatch_batchedVenuePublication() {
	// Each row is a confirmed relation supplied by the two upstream producers.
	// The common delivery coordinate is a completed group, not a guessed timestamp.
	relations := []struct {
		kind                               pivots.Kind
		priceIndex, featureIndex, delivery int64
		quote, pressure                    float64
	}{
		{pivots.Peak, 100, 99, 107, 100.2, 75},
		{pivots.Trough, 104, 104, 107, 97.4, 25},
		{pivots.Peak, 108, 106, 115, 103.8, 71},
		{pivots.Trough, 112, 111, 115, 96.1, 29},
		{pivots.Peak, 117, 117, 125, 105.1, 70},
		{pivots.Trough, 121, 119, 125, 95.2, 32},
		{pivots.Peak, 126, 125, 134, 107.8, 65},
		{pivots.Trough, 131, 131, 134, 94.0, 34},
		{pivots.Peak, 136, 134, 143, 107.4, 67},
		{pivots.Trough, 140, 140, 143, 95.0, 33},
		{pivots.Peak, 144, 144, 153, 110.8, 61},
		{pivots.Trough, 150, 149, 153, 93.5, 38},
		{pivots.Peak, 155, 154, 164, 113.1, 56},
		{pivots.Trough, 161, 161, 164, 92.1, 41},
	}
	const priceRight, featureRight int64 = 2, 1
	price, feature := make([]divergence.Point, len(relations)), make([]divergence.Point, len(relations))
	for i, row := range relations {
		price[i] = point(row.kind, row.priceIndex, row.priceIndex+priceRight, row.delivery, row.quote)
		feature[i] = point(row.kind, row.featureIndex, row.featureIndex+featureRight, row.delivery, row.pressure)
	}
	exact := divergence.Options{MaxLag: 0, MaxSpan: 12, MinPriceMove: 0.5, MinFeatureMove: 1, MaxPoints: 32}
	causal := exact
	causal.MaxLag = 2
	ctx := context.Background()
	baseline, err := divergence.Match(ctx, price, feature, exact)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	result, err := divergence.Match(ctx, price, feature, causal)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("exact rows: pairs=%d/%d misses=%d witnesses=%d\n", len(baseline.Pairs), len(price), baseline.Unmatched, len(baseline.Events))
	fmt.Printf("left lag: pairs=%d/%d misses=%d witnesses=%d\n", len(result.Pairs), len(price), result.Unmatched, len(result.Events))
	first, ok := result.At(0)
	if !ok {
		fmt.Println("no completed evidence group")
		return
	}
	// Consume all witnesses in the first group, including both independent kinds.
	count := 0
	for _, event := range result.Events {
		if event.KnownAt != first.KnownAt {
			break
		}
		count++
		fmt.Printf("publish=%d bearish=%t price rows=%d,%d feature rows=%d,%d\n", event.KnownAt, event.Kind == divergence.Bearish, event.First.Price.Pivot.Index, event.Second.Price.Pivot.Index, event.First.Feature.Pivot.Index, event.Second.Feature.Pivot.Index)
	}
	last, ok := result.LatestEvent()
	if !ok {
		fmt.Println("no latest witness")
		return
	}
	fmt.Printf("group size=%d; latest historical row=%d\n", count, last.KnownAt)
	// Output:
	// exact rows: pairs=6/14 misses=8 witnesses=0
	// left lag: pairs=14/14 misses=0 witnesses=9
	// publish=115 bearish=true price rows=100,108 feature rows=99,106
	// publish=115 bearish=false price rows=104,112 feature rows=104,111
	// group size=2; latest historical row=164
}
