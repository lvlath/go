//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// This standalone audit compares static displayed feasibility with a separate
// synthetic confirmation ledger, then joins horizon evidence without look-ahead.
// Run from the module root: go run ./examples/book_execution.go
package main

import (
	"context"
	"fmt"
	"math"
	"math/big"
	"os"
	"sort"
	"time"

	"github.com/lvlath/go/execution/sweep"
	"github.com/lvlath/go/market/impact"
	"github.com/lvlath/go/market/orderbook"
	"github.com/lvlath/go/timeseries/asof"
)

const (
	episodeID            = "synthetic-execution-007"
	baseTick      int64  = 10_000
	nsPerMS              = int64(time.Millisecond)
	cutNS                = 16_000 * nsPerMS
	requestedLots uint64 = 24
)

// sourceQuote joins explicit availability/revision metadata with one two-sided payload.
// Invalid source observations remain in the feed so they can mask older winners.
type sourceQuote struct {
	observation asof.Observation
	quote       impact.Quote
}

// quoteFeed constructs an independently specified delivery-ordered source tape.
// Millisecond offsets are exact on this synthetic session clock; price offsets use one grid.
func quoteFeed() []sourceQuote {
	type record struct {
		eventMS, availableMS, bidOffset, askOffset int64
		valid                                      bool
	}
	records := []record{
		{1090, 1100, 2, 4, true}, {1200, 1201, 0, 2, true},
		{1390, 1400, 3, 5, true}, {1490, 1500, 1, 3, true},
		{1640, 1650, 0, 0, false}, {1740, 1750, 5, 7, true},
		{1890, 1900, 2, 4, true}, {1990, 2000, 4, 6, true},
		{2090, 2101, 1, 3, true}, {2190, 2200, 3, 5, true}, {2290, 2300, 1, 3, true},
		{15090, 15100, 3, 5, true}, {15200, 15201, -1, 1, true},
		{15380, 15400, 4, 6, true}, {15480, 15500, 2, 4, true},
		{15640, 15650, 0, 0, false}, {15730, 15750, 0, 2, true},
		{15880, 15900, -2, 0, true}, {16000, 16000, 1, 2, true},
		// Valid future suffix: neither observation is known at this report's cut.
		{16090, 16100, 7, 9, true}, {61990, 62000, 10, 12, true},
	}
	feed := make([]sourceQuote, len(records))
	for i, v := range records {
		e, a := v.eventMS*nsPerMS, v.availableMS*nsPerMS
		feed[i] = sourceQuote{observation: asof.Observation{EventNS: e, AvailableNS: a, Revision: 1, Valid: v.valid}}
		if v.valid {
			feed[i].quote = impact.Quote{EventNS: e, AvailableNS: a, BidTick: baseTick + v.bidOffset, AskTick: baseTick + v.askOffset}
		}
	}
	return feed
}

// confirmations supplies twelve separately engineered execution records for one intention.
// No sweep.Part is converted to a fill, even when its price happens to coincide.
func confirmations() []impact.Fill {
	type part struct {
		eventMS, availableMS, priceOffset int64
		lots                              uint64
	}
	parts := []part{
		{100, 150, 1, 1}, {400, 450, 2, 2}, {200, 450, 1, 1}, {500, 550, 3, 3},
		{500, 550, 2, 1}, {750, 800, 4, 2}, {650, 800, 0, 1}, {900, 950, 2, 1},
		{1000, 1150, 3, 2}, {1100, 1250, 5, 1}, {1200, 1400, 4, 1}, {1300, 1500, 1, 1},
	}
	fills := make([]impact.Fill, len(parts))
	for i, p := range parts {
		fills[i] = impact.Fill{Sequence: uint64(100 + 2*i), EventNS: p.eventMS * nsPerMS, AvailableNS: p.availableMS * nsPerMS, PriceTick: baseTick + p.priceOffset, Lots: p.lots}
	}
	return fills
}

// expectedWinner scans the whole admitted prefix independently for one boundary.
// It uses the maximum event/revision/availability tuple rather than the streaming Join cursor.
func expectedWinner(feed []sourceQuote, boundary, age int64) (int, asof.Status) {
	best := -1
	for i, v := range feed {
		if v.observation.AvailableNS > boundary {
			continue
		}
		if best < 0 {
			best = i
			continue
		}
		a, b := v.observation, feed[best].observation
		if a.EventNS > b.EventNS || a.EventNS == b.EventNS && (a.Revision > b.Revision || a.Revision == b.Revision && a.AvailableNS >= b.AvailableNS) {
			best = i
		}
	}
	if best < 0 {
		return best, asof.Missing
	}
	v := feed[best].observation
	if !v.Valid {
		return best, asof.Invalid
	}
	if boundary-v.EventNS > age {
		return best, asof.Stale
	}
	return best, asof.Ready
}

// pairingStats retains absence reasons outside the impact status model, by fill record.
// Missing and stale/invalid source witnesses never become fabricated numeric zeroes.
type pairingStats struct{ ready, stale, invalid, absent, pending int }

// pairMarks joins only matured horizons at a fixed cut and restores delivery order.
// A local ledger copy prevents a previous horizon's mark from leaking into another call.
func pairMarks(ctx context.Context, raw []impact.Fill, feed []sourceQuote, opts impact.Options) ([]impact.Fill, pairingStats, error) {
	var stats pairingStats
	if opts.HorizonNS <= 0 || opts.MaxAgeNS < 0 || opts.MaxAgeNS >= opts.HorizonNS || opts.CutNS < 0 {
		return nil, stats, impact.ErrOptions
	}
	// Validate source delivery order before taking the cut prefix; revision identity is external.
	for i, v := range feed {
		a := v.observation
		if a.EventNS < 0 || a.AvailableNS < a.EventNS {
			return nil, stats, fmt.Errorf("source clock at %d", i)
		}
		if i > 0 {
			b := feed[i-1].observation
			if a.AvailableNS < b.AvailableNS || a.AvailableNS == b.AvailableNS && (a.EventNS < b.EventNS || a.EventNS == b.EventNS && a.Revision <= b.Revision) {
				return nil, stats, fmt.Errorf("source order at %d", i)
			}
		}
	}
	// The source is delivery ordered, so all later observations form an excluded suffix.
	n := sort.Search(len(feed), func(i int) bool { return feed[i].observation.AvailableNS > opts.CutNS })
	prefix := feed[:n]
	observations := make([]asof.Observation, n)
	for i, v := range prefix {
		observations[i] = v.observation
	}
	fills := append(make([]impact.Fill, 0, len(raw)), raw...)
	type coordinate struct {
		due   int64
		index int
	}
	coordinates := make([]coordinate, 0, len(fills))
	for i := range fills {
		f := &fills[i]
		// The adapter must not hide a future confirmation or arithmetic overflow.
		if f.EventNS < 0 || f.AvailableNS > opts.CutNS {
			return nil, stats, impact.ErrClock
		}
		if f.EventNS > math.MaxInt64-opts.HorizonNS {
			return nil, stats, impact.ErrOverflow
		}
		f.HasMark = false
		f.Mark = impact.Quote{}
		due := f.EventNS + opts.HorizonNS
		if due > opts.CutNS {
			stats.pending++
			continue
		}
		coordinates = append(coordinates, coordinate{due: due, index: i})
	}
	// Stable ordering is applied only to query coordinates, never to the fill ledger.
	sort.Slice(coordinates, func(i, j int) bool {
		a, b := coordinates[i], coordinates[j]
		return a.due < b.due || a.due == b.due && a.index < b.index
	})
	queries := make([]asof.Query, len(coordinates))
	for i, q := range coordinates {
		queries[i] = asof.Query{DecisionNS: q.due}
	}
	// Explicit limits describe this admitted source and query extent, not hidden defaults.
	joined, err := asof.Join(ctx, observations, queries, asof.Options{MaxAgeNS: opts.MaxAgeNS, MaxObservations: max(1, len(observations)), MaxQueries: max(1, len(queries))})
	if err != nil {
		return nil, stats, err
	}
	if len(joined.Matches) != len(coordinates) {
		return nil, stats, fmt.Errorf("join extent mismatch")
	}
	for i, q := range coordinates {
		m := joined.Matches[i]
		// Independently verify the exact winner and readiness for this query before projecting it.
		wantIndex, wantStatus := expectedWinner(prefix, q.due, opts.MaxAgeNS)
		if m.Index != wantIndex || m.Status != wantStatus {
			return nil, stats, fmt.Errorf("join witness mismatch at original fill %d", q.index)
		}
		switch m.Status {
		case asof.Ready:
			v := prefix[m.Index]
			fills[q.index].HasMark = true
			fills[q.index].Mark = v.quote
			stats.ready++
		case asof.Stale:
			stats.stale++
		case asof.Invalid:
			stats.invalid++
		case asof.Missing:
			stats.absent++
		default:
			return nil, stats, fmt.Errorf("unexpected join status %d", m.Status)
		}
	}
	return fills, stats, nil
}

// midpoint computes the independent rational midpoint without using impact internals.
func midpoint(q impact.Quote) *big.Rat {
	return new(big.Rat).Quo(new(big.Rat).Add(big.NewRat(q.BidTick, 1), big.NewRat(q.AskTick, 1)), big.NewRat(2, 1))
}

// verifyReport independently expands this bounded synthetic ledger one lot at a time.
// It checks all row fields, exact metrics, population counts and the aggregate identity.
func verifyReport(order impact.Order, fills []impact.Fill, opts impact.Options, r *impact.Result) error {
	if r.IsNil() || len(r.Rows) != len(fills) {
		return fmt.Errorf("report shape")
	}
	var totals [4]big.Rat
	var filled, matched, pending, missing uint64
	ref := midpoint(order.Reference)
	for i, f := range fills {
		row, err := r.At(i)
		if err != nil {
			return err
		}
		price := big.NewRat(f.PriceTick, 1)
		cost := new(big.Rat).Sub(price, ref)
		due := f.EventNS + opts.HorizonNS
		status := impact.Missing
		var move, markout *big.Rat
		if due > opts.CutNS {
			status = impact.Pending
			pending += f.Lots
		} else if f.HasMark {
			status = impact.Matched
			matched += f.Lots
			mark := midpoint(f.Mark)
			move = new(big.Rat).Sub(mark, ref)
			markout = new(big.Rat).Sub(mark, price)
		} else {
			missing += f.Lots
		}
		if row.Index != i || row.Sequence != f.Sequence || row.DueNS != due || row.Lots != f.Lots || row.Status != status || !equalRat(row.Cost, cost) || !equalRat(row.Move, move) || !equalRat(row.Markout, markout) {
			return fmt.Errorf("row %d mismatch", i)
		}
		// Bounded fixture uses a Buy intention; count every executed lot once.
		for j := uint64(0); j < f.Lots; j++ {
			totals[0].Add(&totals[0], cost)
			if f.HasMark {
				totals[1].Add(&totals[1], cost)
				totals[2].Add(&totals[2], move)
				totals[3].Add(&totals[3], markout)
			}
		}
		filled += f.Lots
	}
	if r.FilledLots != filled || r.RemainingLots != order.Lots-filled || r.MatchedLots != matched || r.MissingLots != missing || r.PendingLots != pending {
		return fmt.Errorf("volume reconciliation")
	}
	for i, got := range []*big.Rat{r.CostAll, r.CostMatched, r.MoveMatched, r.MarkoutMatched} {
		weight := matched
		if i == 0 {
			weight = filled
		}
		var want *big.Rat
		if weight > 0 {
			want = new(big.Rat).Quo(&totals[i], new(big.Rat).SetInt(new(big.Int).SetUint64(weight)))
		}
		if !equalRat(got, want) {
			return fmt.Errorf("aggregate %d mismatch", i)
		}
	}
	return nil
}

// equalRat checks exact optional values, preserving nil versus a defined zero.
func equalRat(a, b *big.Rat) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.Cmp(b) == 0
}

// renderRat renders missing metrics explicitly instead of fabricating zero.
func renderRat(r *big.Rat) string {
	if r == nil {
		return "undefined"
	}
	return r.RatString()
}

// run admits independent evidence branches, checks all horizons and only then reports PASS.
func run() error {
	ctx := context.Background()
	bids := []orderbook.Level{{PriceTick: 9999, VolumeLots: 6}, {PriceTick: 9998, VolumeLots: 8}, {PriceTick: 9997, VolumeLots: 12}}
	asks := []orderbook.Level{{PriceTick: 10001, VolumeLots: 5}, {PriceTick: 10002, VolumeLots: 7}, {PriceTick: 10004, VolumeLots: 9}}
	book, err := orderbook.Analyze(ctx, bids, asks, 1)
	if err != nil {
		return err
	}
	metrics, err := book.Metrics()
	if err != nil {
		return err
	}
	model, err := sweep.ComputeBuy(ctx, book, requestedLots, sweep.FullBPS)
	if err != nil {
		return err
	}
	if metrics.Mid.Cmp(big.NewRat(baseTick, 1)) != 0 || model.Taken != 21 || model.Remaining != 3 || model.Stop != sweep.EndOfBook || model.Notional.Cmp(big.NewInt(210055)) != 0 || model.VWAP.Cmp(big.NewRat(210055, 21)) != 0 || len(model.Parts) != 3 {
		return fmt.Errorf("modeled depth witness mismatch")
	}
	for i, part := range model.Parts {
		if part.Rank != i || part.PriceTick != asks[i].PriceTick || part.TakenLots != asks[i].VolumeLots {
			return fmt.Errorf("modeled part %d mismatch", i)
		}
	}
	fmt.Printf("episode=%s grid=integer-ticks/integer-lots cut_ms=%d\n", episodeID, cutNS/nsPerMS)
	fmt.Printf("modeled: taken=%d remaining=%d nominal=%s vwap=%s mid=%s\n", model.Taken, model.Remaining, model.Notional.String(), model.VWAP.RatString(), metrics.Mid.RatString())
	// Decision witness comes from the caller-certified book at time zero, not a sweep part.
	order := impact.Order{Side: impact.Buy, Lots: requestedLots, Reference: impact.Quote{BidTick: metrics.BestBid.PriceTick, AskTick: metrics.BestAsk.PriceTick}}
	raw, feed := confirmations(), quoteFeed()
	// Modify only future source payloads while retaining their delivery keys and revision.
	changed := append([]sourceQuote(nil), feed...)
	for i := range changed {
		if changed[i].observation.AvailableNS > cutNS {
			changed[i].quote.BidTick += 100
			changed[i].quote.AskTick += 100
		}
	}
	policies := []impact.Options{{HorizonNS: int64(time.Second), MaxAgeNS: 50 * nsPerMS, CutNS: cutNS}, {HorizonNS: 15 * int64(time.Second), MaxAgeNS: 100 * nsPerMS, CutNS: cutNS}, {HorizonNS: 60 * int64(time.Second), MaxAgeNS: 200 * nsPerMS, CutNS: cutNS}}
	for _, opts := range policies {
		fills, stats, err := pairMarks(ctx, raw, feed, opts)
		if err != nil {
			return err
		}
		other, otherStats, err := pairMarks(ctx, raw, changed, opts)
		if err != nil {
			return err
		}
		if stats != otherStats || len(fills) != len(other) {
			return fmt.Errorf("future suffix changed pairing")
		}
		for i, f := range fills {
			if f != other[i] {
				return fmt.Errorf("future suffix changed row %d", i)
			}
		}
		r, err := impact.Measure(ctx, order, fills, opts)
		if err != nil {
			return err
		}
		if err = verifyReport(order, fills, opts, r); err != nil {
			return err
		}
		replay, err := impact.Measure(ctx, order, other, opts)
		if err != nil {
			return err
		}
		if err = verifyReport(order, fills, opts, replay); err != nil {
			return err
		}
		if r.FilledLots != 17 || r.RemainingLots != 7 {
			return fmt.Errorf("confirmed quantity is not independent")
		}
		fmt.Printf("confirmed: H=%ds age=%dms fills=%d lots=%d residual=%d matched=%d missing=%d pending=%d\n", opts.HorizonNS/int64(time.Second), opts.MaxAgeNS/nsPerMS, len(fills), r.FilledLots, r.RemainingLots, r.MatchedLots, r.MissingLots, r.PendingLots)
		fmt.Printf("  source rows ready=%d stale=%d invalid=%d absent=%d pending=%d\n", stats.ready, stats.stale, stats.invalid, stats.absent, stats.pending)
		fmt.Printf("  cost_all=%s cost_matched=%s move=%s markout=%s replay=stable\n", renderRat(r.CostAll), renderRat(r.CostMatched), renderRat(r.MoveMatched), renderRat(r.MarkoutMatched))
	}
	fmt.Println("PASS: separate modeled and confirmed evidence; fixed-cut replay verified")
	return nil
}

// main publishes a failure as a nonzero process exit; run owns all local evidence.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// episode=synthetic-execution-007 grid=integer-ticks/integer-lots cut_ms=16000
// modeled: taken=21 remaining=3 nominal=210055 vwap=210055/21 mid=10000
// confirmed: H=1s age=50ms fills=12 lots=17 residual=7 matched=14 missing=3 pending=0
//   source rows ready=9 stale=2 invalid=1 absent=0 pending=0
//   cost_all=43/17 cost_matched=37/14 move=25/7 markout=13/14 replay=stable
// confirmed: H=15s age=100ms fills=12 lots=17 residual=7 matched=12 missing=2 pending=3
//   source rows ready=7 stale=1 invalid=1 absent=0 pending=3
//   cost_all=43/17 cost_matched=8/3 move=5/2 markout=-1/6 replay=stable
// confirmed: H=60s age=200ms fills=12 lots=17 residual=7 matched=0 missing=0 pending=17
//   source rows ready=0 stale=0 invalid=0 absent=0 pending=12
//   cost_all=43/17 cost_matched=undefined move=undefined markout=undefined replay=stable
// PASS: separate modeled and confirmed evidence; fixed-cut replay verified
