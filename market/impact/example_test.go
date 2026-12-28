// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact_test illustrates operational execution-quality audits on synthetic ledgers.
// All prices, lot weights and delivery times are explicit engineered examples, not venue records.
package impact_test

import (
	"context"
	"errors"
	"fmt"
	"math/big"
	"time"

	"github.com/lvlath/go/market/impact"
)

// ExampleMeasure_sides audits the sign convention before comparing execution routes.
//
// Scenario:
//   - A BTC/USD-like parent intention requests 120 lots of 0.001 BTC on a $0.01 tick grid.
//   - Twelve independently supplied child confirmations have unequal sizes and execution prices.
//   - The midpoint rises for some children and falls for others during a one-second markout.
//   - Replaying identical evidence under Sell is a sign-control experiment, not a second actual order.
//
// Process:
//   - Establish a common decision midpoint of 4,200,000 ticks and explicit age/cut.
//   - Measure both signs and inspect the matched weighted cost, move and markout.
//   - Report the residual and the two sign-consistent summaries for the route reviewer.
//
// Complexity: O(n) per report; both results own their independent rows and rationals.
func ExampleMeasure_sides() {
	// Prices below are offsets from the reference midpoint, not floating currency amounts.
	const base int64 = 4_200_000
	order := impact.Order{Side: impact.Buy, Lots: 120, Reference: quote(0, base-2, base+2)}
	// Each row: event ms, confirmation ms, price offset, lots, horizon bid/ask offsets.
	// Explicit quotes are observed and delivered at Event+1000 ms in this fixture.
	fills := scenarioLedger(base, 1000, []scenarioPart{
		{10, 12, 2, 8, true, 7, 9}, {20, 22, 3, 12, true, 4, 6},
		{30, 32, 1, 5, true, -1, 1}, {40, 44, 4, 10, true, 5, 7},
		{50, 53, -1, 6, true, -4, -2}, {60, 62, 0, 9, true, 0, 2},
		{70, 76, 5, 7, true, 6, 8}, {80, 85, 3, 11, true, 3, 5},
		{90, 93, 2, 6, true, 1, 3}, {100, 102, -2, 8, true, -2, 0},
		{110, 113, 1, 4, true, 2, 4}, {120, 124, 4, 10, true, -1, 2},
	})
	opts := impact.Options{HorizonNS: int64(time.Second), MaxAgeNS: 20 * int64(time.Millisecond), CutNS: 2 * int64(time.Second)}
	// Use the same evidence deliberately: opposite side must negate every defined number.
	buy, err := impact.Measure(context.Background(), order, fills, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	order.Side = impact.Sell
	sell, err := impact.Measure(context.Background(), order, fills, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("route-sign audit: filled=%d residual=%d matched=%d\n", buy.FilledLots, buy.RemainingLots, buy.MatchedLots)
	fmt.Printf("buy  cost=%s move=%s markout=%s ticks/lot\n", buy.CostAll.RatString(), buy.MoveMatched.RatString(), buy.MarkoutMatched.RatString())
	fmt.Printf("sell cost=%s move=%s markout=%s ticks/lot\n", sell.CostAll.RatString(), sell.MoveMatched.RatString(), sell.MarkoutMatched.RatString())
	fmt.Printf("matched identity=%t sign control=%t\n", new(big.Rat).Add(buy.CostMatched, buy.MarkoutMatched).Cmp(buy.MoveMatched) == 0, new(big.Rat).Add(buy.MarkoutMatched, sell.MarkoutMatched).Sign() == 0)
	// Output:
	// route-sign audit: filled=96 residual=24 matched=96
	// buy  cost=199/96 move=289/96 markout=15/16 ticks/lot
	// sell cost=-199/96 move=-289/96 markout=-15/16 ticks/lot
	// matched identity=true sign control=true
}

// ExampleMeasure_delayed demonstrates a delayed broker confirmation batch.
//
// Scenario:
//   - A liquid equity sell order has a $0.01 tick and one-share lots.
//   - A temporary delivery stall delays nine confirmations past their one-second horizons.
//   - The market feed separately records horizon quotes with known event and delivery clocks.
//   - A late-arriving replacement quote must be rejected, not used to rewrite the old markout.
//
// Process: keep the original event horizon, calculate the report, then challenge a witness
// with availability one nanosecond after its deadline. Report the number of delayed fills.
// Complexity: two O(n) admissions, one successful O(n) result.
func ExampleMeasure_delayed() {
	const base int64 = 18_250
	order := impact.Order{Side: impact.Sell, Lots: 500, Reference: quote(0, base-1, base+1)}
	fills := scenarioLedger(base, 1000, []scenarioPart{
		{100, 150, -1, 30, true, -5, -3}, {200, 350, -2, 50, true, -4, -1},
		{300, 600, 0, 20, true, -2, 0}, {400, 1600, -4, 45, true, -7, -5},
		{500, 1700, -3, 40, true, -5, -2}, {600, 1800, 1, 35, true, 0, 2},
		{700, 1900, -1, 30, true, -6, -4}, {800, 2100, -5, 60, true, -8, -6},
		{900, 2200, -2, 25, true, -4, -2}, {1000, 2400, 0, 40, true, 1, 3},
		{1100, 2500, -3, 35, true, -5, -3}, {1200, 2700, -1, 45, true, -3, -1},
	})
	opts := impact.Options{HorizonNS: int64(time.Second), MaxAgeNS: 50 * int64(time.Millisecond), CutNS: 3 * int64(time.Second)}
	// The paired source events occurred 20 ms before each due and were available by due.
	for i := range fills {
		fills[i].Mark.EventNS -= 20 * int64(time.Millisecond)
	}
	r, err := impact.Measure(context.Background(), order, fills, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	late := 0
	for i, row := range r.Rows {
		if fills[i].AvailableNS > row.DueNS {
			late++
		}
	}
	fmt.Printf("broker recovery: fills=%d delayed=%d matched lots=%d residual=%d\n", len(r.Rows), late, r.MatchedLots, r.RemainingLots)
	fmt.Printf("cost=%s move=%s markout=%s ticks/share\n", r.CostAll.RatString(), r.MoveMatched.RatString(), r.MarkoutMatched.RatString())
	// Challenge an otherwise legitimate mark: delivery after Due is forbidden even if before Cut.
	fills[3].Mark.AvailableNS = r.Rows[3].DueNS + 1
	bad, err := impact.Measure(context.Background(), order, fills, opts)
	fmt.Printf("late replacement rejected=%t no report=%t\n", errors.Is(err, impact.ErrClock), bad.IsNil())
	// Output:
	// broker recovery: fills=12 delayed=9 matched lots=455 residual=45
	// cost=185/91 move=41/13 markout=102/91 ticks/share
	// late replacement rejected=true no report=true
}

// ExampleMeasure_coverage separates feed loss from immature labels during a live review.
//
// Scenario:
//   - A futures execution ledger records 12 slices, including progressively more adverse prices.
//   - The first report has missing horizon witnesses from a feed gap and five pending slices.
//   - The later cut matures those slices without inventing observations or losing filled lots.
//
// Process: measure at the initial cut, calculate exact coverage as matched/filled lots,
// and use MeasureAt with a later cut on the same admitted source snapshot. The matched
// attribution identity must hold; the all-filled mean need not equal the matched mean.
// Complexity: O(n) per cut, O(n) detached evidence per report.
func ExampleMeasure_coverage() {
	const base int64 = 5300
	order := impact.Order{Side: impact.Buy, Lots: 85, Reference: quote(0, base-1, base+1)}
	fills := scenarioLedger(base, 1000, []scenarioPart{
		{100, 105, 1, 4, true, 2, 4}, {200, 206, 2, 6, true, 0, 2},
		{300, 305, 3, 5, false, 0, 0}, {400, 406, -1, 7, true, -2, 1},
		{500, 505, 2, 3, false, 0, 0}, {600, 607, 1, 8, true, 3, 5},
		{700, 708, 0, 5, true, -1, 1}, {800, 806, 6, 7, false, 0, 0},
		{900, 910, 8, 4, false, 0, 0}, {1000, 1012, 7, 9, false, 0, 0},
		{1100, 1110, 5, 6, false, 0, 0}, {1200, 1220, 9, 8, false, 0, 0},
	})
	opts := impact.Options{HorizonNS: int64(time.Second), MaxAgeNS: 20 * int64(time.Millisecond), CutNS: 1700 * int64(time.Millisecond)}
	r, err := impact.Measure(context.Background(), order, fills, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Match coverage uses executed weight, not rows, order lots or only matured rows.
	coverage := new(big.Rat).SetFrac(new(big.Int).SetUint64(r.MatchedLots), new(big.Int).SetUint64(r.FilledLots))
	fmt.Printf("cut=1700ms filled=%d remaining=%d matched=%d missing=%d pending=%d coverage=%s\n", r.FilledLots, r.RemainingLots, r.MatchedLots, r.MissingLots, r.PendingLots, coverage.RatString())
	fmt.Printf("cost all=%s matched=%s move=%s markout=%s\n", r.CostAll.RatString(), r.CostMatched.RatString(), r.MoveMatched.RatString(), r.MarkoutMatched.RatString())
	later, err := impact.MeasureAt(context.Background(), order, fills, opts, 2300*int64(time.Millisecond))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("cut=2300ms matched=%d missing=%d pending=%d cost unchanged=%t\n", later.MatchedLots, later.MissingLots, later.PendingLots, later.CostAll.Cmp(r.CostAll) == 0)
	fmt.Printf("matched identity=%t all-cost substitution valid=%t\n", new(big.Rat).Add(later.CostMatched, later.MarkoutMatched).Cmp(later.MoveMatched) == 0, new(big.Rat).Add(later.CostAll, later.MarkoutMatched).Cmp(later.MoveMatched) == 0)
	// Output:
	// cut=1700ms filled=72 remaining=13 matched=30 missing=8 pending=34 coverage=5/12
	// cost all=277/72 matched=17/30 move=31/20 markout=59/60
	// cut=2300ms matched=30 missing=42 pending=0 cost unchanged=true
	// matched identity=true all-cost substitution valid=false
}

// ExampleMeasure_sequence preserves an execution gateway's delivery identities.
//
// Scenario:
//   - An FX gateway batches confirmations from several matching-engine partitions.
//   - Multiple records share an event timestamp and an identical price, but distinct IDs.
//   - Some earlier execution events arrive after later ones, while delivery is nondecreasing.
//
// Process: use exact-time source witnesses, preserve sequence, and recover selected original
// rows by index for reconciliation. Event-time sorting would destroy the delivery identity.
// Complexity: O(n) admission and attribution; each At is bounded O(1).
func ExampleMeasure_sequence() {
	const base int64 = 108_500 // e.g. EUR/USD tick 0.00001, one lot per agreed grid.
	order := impact.Order{Side: impact.Buy, Lots: 80, Reference: quote(0, base-1, base+1)}
	fills := scenarioLedger(base, 1000, []scenarioPart{
		{120, 200, 1, 4, true, 2, 4}, {80, 200, 1, 3, true, -1, 1},
		{120, 200, 1, 7, true, 2, 4}, {90, 210, 2, 5, true, 1, 3},
		{90, 210, 2, 4, true, 1, 3}, {160, 215, 3, 8, true, 3, 6},
		{140, 215, 0, 2, true, 0, 2}, {180, 220, 4, 9, true, 4, 6},
		{100, 220, -1, 5, true, -2, 0}, {180, 220, 4, 6, true, 4, 6},
		{110, 230, 1, 7, true, 0, 2}, {200, 240, 3, 4, true, 2, 4},
	})
	// Local sequence numbers need not start at one or be contiguous.
	for i := range fills {
		fills[i].Sequence = uint64(8100 + 3*i)
	}
	r, err := impact.MeasureExact(context.Background(), order, fills, int64(time.Second), 2*int64(time.Second))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("gateway batch: confirmed rows=%d matched lots=%d residual=%d\n", len(r.Rows), r.MatchedLots, r.RemainingLots)
	for _, i := range []int{0, 1, 2, 8, 11} {
		row, err := r.At(i)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		fmt.Printf("index=%d seq=%d due_ms=%d lots=%d cost=%s\n", row.Index, row.Sequence, row.DueNS/int64(time.Millisecond), row.Lots, row.Cost.RatString())
	}
	// Output:
	// gateway batch: confirmed rows=12 matched lots=64 residual=16
	// index=0 seq=8100 due_ms=1120 lots=4 cost=1
	// index=1 seq=8103 due_ms=1080 lots=3 cost=1
	// index=2 seq=8106 due_ms=1120 lots=7 cost=1
	// index=8 seq=8124 due_ms=1100 lots=5 cost=-1
	// index=11 seq=8133 due_ms=1200 lots=4 cost=3
}

// ExampleResult_At demonstrates safe export of evidence to a dispute-review workstation.
//
// Scenario:
//   - An energy contract execution review holds a frozen report and a separate live feed buffer.
//   - An analyst annotates a copy of one child execution; a second reviewer requests the same row.
//   - Some horizon observations are missing; their absent numbers must not become fabricated zeros.
//
// Process: retain a separate report, mutate an exported row and the source buffer only after
// calculation, and compare the original row and another independent copy. The original report
// is caller-owned, so direct mutation of its own Rows would not be safe for shared readers.
// Complexity: O(n) report construction, bounded O(1) detached row access.
func ExampleResult_At() {
	const base int64 = 8150
	order := impact.Order{Side: impact.Buy, Lots: 60, Reference: quote(0, base-1, base+2)}
	fills := scenarioLedger(base, 1000, []scenarioPart{
		{100, 105, 2, 4, true, 3, 4}, {200, 205, 1, 5, true, 0, 2},
		{300, 307, 0, 3, false, 0, 0}, {400, 405, 3, 6, true, 2, 5},
		{500, 508, -1, 4, true, -2, 1}, {600, 608, 2, 5, true, 1, 4},
		{700, 710, 4, 2, false, 0, 0}, {800, 811, 1, 4, true, 2, 3},
		{900, 910, 3, 5, true, 4, 6}, {1000, 1006, 0, 3, true, -1, 2},
		{1100, 1106, 2, 4, true, 2, 5}, {1200, 1207, 1, 6, true, 1, 4},
	})
	r, err := impact.MeasureExact(context.Background(), order, fills, int64(time.Second), 3*int64(time.Second))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	a, err := r.At(0)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	b, err := r.At(0)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	missing, err := r.At(2)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// An analyst changes a detached annotation, while an input buffer is recycled.
	a.Cost.SetInt64(999)
	a.Move.SetInt64(-999)
	a.Markout.SetInt64(0)
	fills[0] = impact.Fill{}
	fmt.Printf("dispute archive: rows=%d matched lots=%d cost=%s\n", len(r.Rows), r.MatchedLots, r.CostAll.RatString())
	fmt.Printf("annotation=%s original=%s second copy=%s\n", a.Cost.RatString(), r.Rows[0].Cost.RatString(), b.Cost.RatString())
	fmt.Printf("missing move=%t missing markout=%t original markout=%s\n", missing.Move == nil, missing.Markout == nil, r.Rows[0].Markout.RatString())
	// Output:
	// dispute archive: rows=12 matched lots=46 cost=35/34
	// annotation=999 original=3/2 second copy=3/2
	// missing move=true missing markout=true original markout=3/2
}
