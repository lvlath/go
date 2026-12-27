// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook_test demonstrates operational snapshot admission and consumption.
// AI-Hints: these engineered fixtures are not historical venue records or executable fills.
package orderbook_test

import (
	"context"
	"errors"
	"fmt"
	"math/big"
	"math/bits"

	"github.com/lvlath/go/market/orderbook"
)

// ExampleAnalyze_depth compares top-of-book pressure with deeper displayed liquidity.
//
// Scenario:
//   - A BTC/USDT-like feed has tick size 0.01 quote units and lot size 0.00001 base units.
//   - An engineered snapshot has a large best bid but thicker offers at deeper ranks.
//   - A feature publisher records K=1,5,12 separately on the same available observation.
//
// Process:
//   - Admit the complete two-sided book for each declared feature depth.
//   - Report checked prefix volumes, exact W and I; retain the full rank extent.
//   - Use a sign disagreement to flag a top-only liquidity feature for research review.
//
// Complexity: each admission is O(nb+na+K); each metrics read is O(1) in depth.
func ExampleAnalyze_depth() {
	// Synthetic nonuniform prices and quantities, already converted onto a common grid.
	bids := []orderbook.Level{
		{PriceTick: 6249950, VolumeLots: 840},
		{PriceTick: 6249949, VolumeLots: 200},
		{PriceTick: 6249945, VolumeLots: 180},
		{PriceTick: 6249944, VolumeLots: 140},
		{PriceTick: 6249940, VolumeLots: 90},
		{PriceTick: 6249932, VolumeLots: 100},
		{PriceTick: 6249920, VolumeLots: 150},
		{PriceTick: 6249919, VolumeLots: 80},
		{PriceTick: 6249910, VolumeLots: 70},
		{PriceTick: 6249905, VolumeLots: 90},
		{PriceTick: 6249892, VolumeLots: 100},
		{PriceTick: 6249870, VolumeLots: 60},
	}
	asks := []orderbook.Level{
		{PriceTick: 6249952, VolumeLots: 160},
		{PriceTick: 6249953, VolumeLots: 190},
		{PriceTick: 6249957, VolumeLots: 390},
		{PriceTick: 6249960, VolumeLots: 650},
		{PriceTick: 6249964, VolumeLots: 850},
		{PriceTick: 6249975, VolumeLots: 500},
		{PriceTick: 6249977, VolumeLots: 700},
		{PriceTick: 6249980, VolumeLots: 610},
		{PriceTick: 6249989, VolumeLots: 250},
		{PriceTick: 6250000, VolumeLots: 600},
		{PriceTick: 6250010, VolumeLots: 350},
		{PriceTick: 6250040, VolumeLots: 400},
	}
	// Freeze the feature depths before consuming the observation.
	var topSign int
	var topWeighted *big.Rat
	disagreement := false
	for _, k := range []int{1, 5, 12} {
		snapshot, err := orderbook.Analyze(context.Background(), bids, asks, k)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		m, err := snapshot.Metrics()
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		// Keep each depth in the feature key; neither mean should change across K.
		if k == 1 {
			topSign = m.Imbalance.Sign()
			topWeighted = m.WeightedMid
		} else {
			if m.WeightedMid.Cmp(topWeighted) != 0 {
				fmt.Println("unexpected weighted-mid drift")
				return
			}
			disagreement = disagreement || m.Imbalance.Sign() != topSign
		}
		fmt.Printf("K=%d bid=%d ask=%d spread=%d W=%s I=%s counts=%d/%d\n", k, m.BidLots, m.AskLots, m.SpreadTicks, m.WeightedMid.RatString(), m.Imbalance.RatString(), m.BidCount, m.AskCount)
	}
	// Flag sign disagreement without selecting a depth based on future outcomes.
	fmt.Printf("depth_sign_disagreement=%t\n", disagreement)
	// Output:
	// K=1 bid=840 ask=160 spread=2 W=156248792/25 I=17/25 counts=12/12
	// K=5 bid=1450 ask=2240 spread=2 W=156248792/25 I=-79/369 counts=12/12
	// K=12 bid=2100 ask=5650 spread=2 W=156248792/25 I=-71/155 counts=12/12
	// depth_sign_disagreement=true
}

// ExampleAnalyze_asymmetry audits visible offer liquidity for an execution simulator.
//
// Scenario:
//   - An engineered ETH-like snapshot uses 0.01 quote-unit ticks and 0.001 base-unit lots.
//   - A large resting bid and a thin best ask move W near the ask, not toward the bid.
//   - A research service also needs to inspect every visible ask, not merely K=3.
//
// Process:
//   - Build a snapshot at explicit K=3 and record the exact quote statistics.
//   - Use Counts and Ask to inspect displayed lots inside a caller-selected price band.
//   - Report displayed quantity only; the example does not model queueing or fills.
//
// Complexity: admission O(nb+na+K); the visible-band scan O(na) and allocation-free rank access.
func ExampleAnalyze_asymmetry() {
	bids := []orderbook.Level{
		{PriceTick: 250000, VolumeLots: 990},
		{PriceTick: 249998, VolumeLots: 1200},
		{PriceTick: 249996, VolumeLots: 800},
		{PriceTick: 249991, VolumeLots: 400},
		{PriceTick: 249990, VolumeLots: 900},
		{PriceTick: 249980, VolumeLots: 750},
		{PriceTick: 249977, VolumeLots: 650},
		{PriceTick: 249975, VolumeLots: 500},
		{PriceTick: 249970, VolumeLots: 800},
		{PriceTick: 249960, VolumeLots: 600},
		{PriceTick: 249955, VolumeLots: 700},
		{PriceTick: 249950, VolumeLots: 450},
		{PriceTick: 249945, VolumeLots: 400},
		{PriceTick: 249940, VolumeLots: 350},
		{PriceTick: 249938, VolumeLots: 320},
		{PriceTick: 249930, VolumeLots: 300},
	}
	asks := []orderbook.Level{
		{PriceTick: 250004, VolumeLots: 10},
		{PriceTick: 250005, VolumeLots: 30},
		{PriceTick: 250008, VolumeLots: 45},
		{PriceTick: 250011, VolumeLots: 60},
		{PriceTick: 250015, VolumeLots: 80},
		{PriceTick: 250020, VolumeLots: 120},
		{PriceTick: 250025, VolumeLots: 200},
		{PriceTick: 250030, VolumeLots: 250},
		{PriceTick: 250033, VolumeLots: 300},
		{PriceTick: 250040, VolumeLots: 350},
		{PriceTick: 250050, VolumeLots: 400},
		{PriceTick: 250060, VolumeLots: 500},
	}
	const depth = 3
	const maxTick = 250025 // Caller-owned observation band, not an order or execution policy.
	snapshot, err := orderbook.Analyze(context.Background(), bids, asks, depth)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	m, err := snapshot.Metrics()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	nb, na, err := snapshot.Counts()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("counts=%d/%d K=%d M=%s W=%s I=%s\n", nb, na, m.Depth, m.Mid.RatString(), m.WeightedMid.RatString(), m.Imbalance.RatString())
	// Count individual visible levels in the band, including ranks beyond K.
	// This band can exceed the feature prefix: check its own independent uint64 sum.
	var displayed uint64
	var levels int
	for rank := 0; rank < na; rank++ {
		level, err := snapshot.Ask(rank)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if level.PriceTick > maxTick {
			break
		}
		next, carry := bits.Add64(displayed, level.VolumeLots, 0)
		if carry != 0 {
			fmt.Println("displayed band volume overflow")
			return
		}
		displayed = next
		levels++
	}
	fmt.Printf("band<=%d levels=%d displayed_lots=%d prefix_ask_lots=%d\n", maxTick, levels, displayed, m.AskLots)
	// Output:
	// counts=16/12 K=3 M=250002 W=6250099/25 I=581/615
	// band<=250025 levels=7 displayed_lots=545 prefix_ask_lots=85
}

// ExampleAnalyze_tail demonstrates admission quarantine after a corrupted materialized L2 update.
//
// Scenario:
//   - A normalized snapshot arrives after a reconnect; the last offer has zero lots.
//   - A feature job only requests K=1, but an execution consumer needs every rank.
//
// Process:
//   - Reject the entire book and retain the missing observation in the scheduled cohort.
//   - Only a newly supplied, independently synchronized snapshot may restore availability.
//   - Do not filter the bad row or fall back to an invented L1 observation.
//
// Complexity: O(nb+na) validation; no owning copy on this late row refusal.
func ExampleAnalyze_tail() {
	bids := []orderbook.Level{
		{PriceTick: 10000, VolumeLots: 90},
		{PriceTick: 9999, VolumeLots: 60},
		{PriceTick: 9997, VolumeLots: 80},
		{PriceTick: 9996, VolumeLots: 100},
		{PriceTick: 9994, VolumeLots: 55},
		{PriceTick: 9991, VolumeLots: 44},
		{PriceTick: 9988, VolumeLots: 70},
		{PriceTick: 9985, VolumeLots: 20},
		{PriceTick: 9980, VolumeLots: 13},
		{PriceTick: 9977, VolumeLots: 15},
		{PriceTick: 9970, VolumeLots: 50},
		{PriceTick: 9960, VolumeLots: 90},
	}
	asks := []orderbook.Level{
		{PriceTick: 10003, VolumeLots: 40},
		{PriceTick: 10004, VolumeLots: 30},
		{PriceTick: 10005, VolumeLots: 80},
		{PriceTick: 10009, VolumeLots: 70},
		{PriceTick: 10010, VolumeLots: 100},
		{PriceTick: 10014, VolumeLots: 90},
		{PriceTick: 10016, VolumeLots: 60},
		{PriceTick: 10019, VolumeLots: 35},
		{PriceTick: 10025, VolumeLots: 20},
		{PriceTick: 10028, VolumeLots: 40},
		{PriceTick: 10031, VolumeLots: 50},
		{PriceTick: 10035, VolumeLots: 70},
		{PriceTick: 10038, VolumeLots: 85},
		{PriceTick: 10040, VolumeLots: 90},
		{PriceTick: 10045, VolumeLots: 100},
	}
	// Simulate a malformed adapter output: a deletion delta leaked into materialized L2.
	// The original engineered valid fixture is retained separately as a replacement snapshot.
	corrupted := append([]orderbook.Level(nil), asks...)
	corrupted[len(corrupted)-1].VolumeLots = 0
	rejected, err := orderbook.Analyze(context.Background(), bids, corrupted, 1)
	fmt.Printf("source=damaged ready=%t volume_error=%t\n", rejected != nil, errors.Is(err, orderbook.ErrVolume))
	// A feature publisher records the refusal; no number is emitted for this observation.
	if rejected != nil || !errors.Is(err, orderbook.ErrVolume) {
		return
	}
	// This is a separately supplied replacement fixture, not a repair inside orderbook.
	restored, err := orderbook.Analyze(context.Background(), bids, asks, 1)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	nb, na, err := restored.Counts()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	tail, err := restored.Ask(na - 1)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("source=replacement ready=true counts=%d/%d tail_tick=%d tail_lots=%d\n", nb, na, tail.PriceTick, tail.VolumeLots)
	// Output:
	// source=damaged ready=false volume_error=true
	// source=replacement ready=true counts=12/15 tail_tick=10045 tail_lots=100
}

// ExampleSnapshotResult_Metrics preserves evidence while an ingestion buffer is recycled.
//
// Scenario:
//   - A feed adapter reuses its level arrays after publishing an admitted research observation.
//   - A diagnostic reader mutates its private feature values during formatting/normalization.
//   - Another reader must still see the original snapshot and deep offer rank.
//
// Process: publish, recycle the original buffers, mutate returned rationals, read again.
// Complexity: one owning O(nb+na) copy; independent O(1) metrics and rank reads.
func ExampleSnapshotResult_Metrics() {
	bids := []orderbook.Level{
		{PriceTick: 80000, VolumeLots: 60},
		{PriceTick: 79999, VolumeLots: 45},
		{PriceTick: 79995, VolumeLots: 35},
		{PriceTick: 79990, VolumeLots: 30},
		{PriceTick: 79987, VolumeLots: 25},
		{PriceTick: 79980, VolumeLots: 22},
		{PriceTick: 79978, VolumeLots: 18},
		{PriceTick: 79970, VolumeLots: 15},
		{PriceTick: 79966, VolumeLots: 20},
		{PriceTick: 79963, VolumeLots: 12},
		{PriceTick: 79960, VolumeLots: 10},
		{PriceTick: 79955, VolumeLots: 11},
	}
	asks := []orderbook.Level{
		{PriceTick: 80002, VolumeLots: 20},
		{PriceTick: 80004, VolumeLots: 30},
		{PriceTick: 80005, VolumeLots: 40},
		{PriceTick: 80009, VolumeLots: 15},
		{PriceTick: 80012, VolumeLots: 30},
		{PriceTick: 80017, VolumeLots: 50},
		{PriceTick: 80020, VolumeLots: 60},
		{PriceTick: 80023, VolumeLots: 25},
		{PriceTick: 80028, VolumeLots: 20},
		{PriceTick: 80032, VolumeLots: 15},
		{PriceTick: 80037, VolumeLots: 14},
		{PriceTick: 80045, VolumeLots: 10},
	}
	snapshot, err := orderbook.Analyze(context.Background(), bids, asks, 4)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	view, err := snapshot.Metrics()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("published M=%s W=%s I=%s\n", view.Mid.RatString(), view.WeightedMid.RatString(), view.Imbalance.RatString())
	// Feed memory can now be reused; only the caller's local rational objects are mutated.
	clear(bids)
	clear(asks)
	view.Mid.SetInt64(0)
	view.WeightedMid.Num().SetInt64(0)
	view.Imbalance.SetInt64(0)
	preserved, err := snapshot.Metrics()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	_, na, err := snapshot.Counts()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	tail, err := snapshot.Ask(na - 1)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("retained M=%s W=%s I=%s tail=%d:%d\n", preserved.Mid.RatString(), preserved.WeightedMid.RatString(), preserved.Imbalance.RatString(), tail.PriceTick, tail.VolumeLots)
	// Output:
	// published M=80001 W=160003/2 I=13/55
	// retained M=80001 W=160003/2 I=13/55 tail=80045:10
}

// ExampleAnalyze_mirror detects directional feature bugs in a market research pipeline.
//
// Scenario:
//   - A model owner wants the pressure feature to obey bid/ask exchange symmetry.
//   - Reflect an engineered book around an explicit center and exchange its sides.
//   - This is a metamorphic diagnostic, not a second observed market or a price forecast.
//
// Process: evaluate both admissible books with the same K and check exact symmetry.
// Complexity: two O(nb+na+K) admissions and O(nb+na) engineered reflection storage.
func ExampleAnalyze_mirror() {
	bids := []orderbook.Level{
		{PriceTick: 49998, VolumeLots: 300},
		{PriceTick: 49997, VolumeLots: 200},
		{PriceTick: 49993, VolumeLots: 100},
		{PriceTick: 49990, VolumeLots: 90},
		{PriceTick: 49985, VolumeLots: 70},
		{PriceTick: 49982, VolumeLots: 40},
		{PriceTick: 49980, VolumeLots: 30},
		{PriceTick: 49978, VolumeLots: 25},
		{PriceTick: 49975, VolumeLots: 20},
		{PriceTick: 49970, VolumeLots: 15},
		{PriceTick: 49965, VolumeLots: 10},
		{PriceTick: 49961, VolumeLots: 5},
	}
	asks := []orderbook.Level{
		{PriceTick: 50004, VolumeLots: 100},
		{PriceTick: 50006, VolumeLots: 80},
		{PriceTick: 50007, VolumeLots: 50},
		{PriceTick: 50009, VolumeLots: 120},
		{PriceTick: 50012, VolumeLots: 100},
		{PriceTick: 50015, VolumeLots: 60},
		{PriceTick: 50017, VolumeLots: 40},
		{PriceTick: 50020, VolumeLots: 30},
		{PriceTick: 50022, VolumeLots: 20},
		{PriceTick: 50025, VolumeLots: 15},
		{PriceTick: 50029, VolumeLots: 10},
		{PriceTick: 50035, VolumeLots: 5},
		{PriceTick: 50040, VolumeLots: 3},
	}
	const depth = 5
	const twiceCenter int64 = 100000
	original, err := orderbook.Analyze(context.Background(), bids, asks, depth)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	m, err := original.Metrics()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Reflection reverses numeric price direction and therefore exchanges bid/ask roles.
	mirroredBids := make([]orderbook.Level, len(asks))
	mirroredAsks := make([]orderbook.Level, len(bids))
	for i, l := range asks {
		mirroredBids[i] = orderbook.Level{PriceTick: twiceCenter - l.PriceTick, VolumeLots: l.VolumeLots}
	}
	for i, l := range bids {
		mirroredAsks[i] = orderbook.Level{PriceTick: twiceCenter - l.PriceTick, VolumeLots: l.VolumeLots}
	}
	reflected, err := orderbook.Analyze(context.Background(), mirroredBids, mirroredAsks, depth)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	v, err := reflected.Metrics()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Use exact identities rather than rounded decimal tolerances.
	sameSpread := m.SpreadTicks == v.SpreadTicks
	oppositeI := new(big.Rat).Neg(m.Imbalance).Cmp(v.Imbalance) == 0
	reflectedW := new(big.Rat).Add(m.WeightedMid, v.WeightedMid).Cmp(big.NewRat(twiceCenter, 1)) == 0
	reflectedM := new(big.Rat).Add(m.Mid, v.Mid).Cmp(big.NewRat(twiceCenter, 1)) == 0
	fmt.Printf("I=%s -> %s; W=%s -> %s; spread=%d\n", m.Imbalance.RatString(), v.Imbalance.RatString(), m.WeightedMid.RatString(), v.WeightedMid.RatString(), m.SpreadTicks)
	fmt.Printf("spread=%t imbalance=%t weighted=%t mid=%t counts=%d/%d -> %d/%d\n", sameSpread, oppositeI, reflectedW, reflectedM, m.BidCount, m.AskCount, v.BidCount, v.AskCount)
	// Output:
	// I=31/121 -> -31/121; W=100005/2 -> 99995/2; spread=6
	// spread=true imbalance=true weighted=true mid=true counts=12/13 -> 13/12
}

// ExampleAnalyzeL1 demonstrates coverage-aware monitoring on a scheduled quote grid.
//
// Scenario:
//   - Twelve engineered scheduled top-of-book observations include one missing pair,
//     one crossed quote and one malformed quantity after an adapter interruption.
//   - The monitor tracks admitted observations independently of the imbalance sign.
//   - No missing observation is fabricated as a zero-imbalance record or as L2.
//
// Process: apply an external availability flag, admit each real quote pair, count coverage.
// Complexity: O(n) time for n scheduled observations, O(1) per snapshot and read.
func ExampleAnalyzeL1() {
	type observation struct {
		available bool
		bid, ask  orderbook.Level
	}
	rows := []observation{
		{true, orderbook.Level{PriceTick: 10000, VolumeLots: 50}, orderbook.Level{PriceTick: 10002, VolumeLots: 50}},
		{true, orderbook.Level{PriceTick: 10001, VolumeLots: 70}, orderbook.Level{PriceTick: 10003, VolumeLots: 30}},
		{true, orderbook.Level{PriceTick: 10002, VolumeLots: 60}, orderbook.Level{PriceTick: 10004, VolumeLots: 40}},
		{false, orderbook.Level{}, orderbook.Level{}},
		{true, orderbook.Level{PriceTick: 10004, VolumeLots: 25}, orderbook.Level{PriceTick: 10003, VolumeLots: 50}},
		{true, orderbook.Level{PriceTick: 10001, VolumeLots: 25}, orderbook.Level{PriceTick: 10004, VolumeLots: 75}},
		{true, orderbook.Level{PriceTick: 10000, VolumeLots: 50}, orderbook.Level{PriceTick: 10002, VolumeLots: 0}},
		{true, orderbook.Level{PriceTick: 10000, VolumeLots: 80}, orderbook.Level{PriceTick: 10003, VolumeLots: 20}},
		{true, orderbook.Level{PriceTick: 10002, VolumeLots: 25}, orderbook.Level{PriceTick: 10003, VolumeLots: 75}},
		{true, orderbook.Level{PriceTick: 10001, VolumeLots: 40}, orderbook.Level{PriceTick: 10003, VolumeLots: 40}},
		{true, orderbook.Level{PriceTick: 10002, VolumeLots: 40}, orderbook.Level{PriceTick: 10004, VolumeLots: 60}},
		{true, orderbook.Level{PriceTick: 10001, VolumeLots: 90}, orderbook.Level{PriceTick: 10005, VolumeLots: 10}},
	}
	var admitted, missing, crossed, invalid, balanced int
	for _, row := range rows {
		// External readiness remains distinct from valid numeric zeros.
		if !row.available {
			missing++
			continue
		}
		snapshot, err := orderbook.AnalyzeL1(context.Background(), row.bid, row.ask)
		if err != nil {
			switch {
			case errors.Is(err, orderbook.ErrCrossed):
				crossed++
			case errors.Is(err, orderbook.ErrVolume):
				invalid++
			default:
				fmt.Println("error:", err)
				return
			}
			continue
		}
		m, err := snapshot.Metrics()
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		admitted++
		if m.Imbalance.Sign() == 0 {
			balanced++
		}
	}
	// Keep the scheduled denominator; balanced admitted records are not missing.
	fmt.Printf("scheduled=%d admitted=%d missing=%d crossed=%d invalid=%d balanced=%d\n", len(rows), admitted, missing, crossed, invalid, balanced)
	fmt.Printf("coverage=%s\n", big.NewRat(int64(admitted), int64(len(rows))).RatString())
	// Output:
	// scheduled=12 admitted=9 missing=1 crossed=1 invalid=1 balanced=2
	// coverage=3/4
}
