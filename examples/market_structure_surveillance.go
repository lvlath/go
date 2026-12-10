//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Market structure surveillance for an engineered, finalized five-minute feed.
// Run from the module root: go run ./examples/market_structure_surveillance.go
// Preserve every source slot; derive synthetic OHLC explicitly, not as history.
// The three inherited regression fixtures keep their original data and checks.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"
	"time"

	"github.com/lvlath/go/indicators/atr"
	"github.com/lvlath/go/indicators/donchian"
	"github.com/lvlath/go/market/candleshape"
	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/market/fvg"
	"github.com/lvlath/go/timeseries/pivots"
	"github.com/lvlath/go/timeseries/series"
)

// structureFixture is the original close-only double-turn dataset. The missing
// quote consumes slot 27. The reflected second run is engineered, not historical.
func structureFixture() ([]float64, []bool, doubleturn.Options) {
	first := []float64{93, 94, 95, 97, 99, 102, 105, 103, 100, 98, 96, 94, 92, 93, 95, 98, 100, 102, 104, 102, 100, 98, 96, 94, 92, 91, 90}
	const mirrorAnchor = 200.0
	closes := make([]float64, 0, 2*len(first)+1)
	closes = append(closes, first...)
	closes = append(closes, math.NaN())
	for _, price := range first {
		closes = append(closes, mirrorAnchor-price)
	}
	valid := make([]bool, len(closes))
	for i := range valid {
		valid[i] = i != len(first)
	}
	return closes, valid, doubleturn.Options{Pivots: pivots.Options{Left: 5, Right: 5}, MinSeparation: 8, MaxSeparation: 20, MaxWait: 4, Tolerance: .015, MinDepth: .08}
}

// auditSurveillance joins seven actual package artifacts on a shared original
// grid. A missing price terminates all contiguous-run computations, but never
// shifts absolute event coordinates. The simple arrival policy is explicit:
// finalized observations arrive two seconds after their scheduled close.
func auditSurveillance(ctx context.Context) error {
	closes, valid, opts := structureFixture()
	const periodATR, periodRange = 4, 5
	const cadence = 5 * time.Minute
	start := time.Date(2026, 1, 5, 9, 5, 0, 0, time.UTC)
	n := len(closes)
	bars := make([]candleshape.Bar, n)
	high, low := make([]float64, n), make([]float64, n)
	observedTimes := make([]int64, 0, n)
	observedCloses := make([]float64, 0, n)
	for i, c := range closes {
		if !valid[i] {
			bars[i] = candleshape.Bar{Open: math.NaN(), High: math.Inf(1)}
			continue
		}
		// Explicit synthetic morphology; prices are in USD/share. No intrabar path
		// is inferred. Vary the opening displacement and include one valid flat bar.
		o := c + float64(i%3-1)*.5
		h, l := max(o, c)+1, min(o, c)-.5
		if i == 0 {
			o, h, l = c, c, c
		}
		bars[i] = candleshape.Bar{Open: o, High: h, Low: l, Close: c}
		high[i], low[i] = h, l
		observedTimes = append(observedTimes, start.Add(time.Duration(i)*cadence).UnixNano())
		observedCloses = append(observedCloses, c)
	}
	// Compact *only* the finite timestamp/price pairs for grid admission. Never
	// feed the compacted sequence to a stateful/window algorithm.
	grid, err := series.Validate(observedTimes, observedCloses, series.GridOptions{CadenceNS: int64(cadence), AllowGaps: true})
	if err != nil {
		return err
	}
	if grid.Samples != 54 || len(grid.Gaps) != 1 || grid.Gaps[0].AfterIndex != 26 || grid.Gaps[0].MissingCount != 1 {
		return fmt.Errorf("unexpected grid evidence: %+v", grid)
	}
	shapes, err := candleshape.Analyze(ctx, bars, valid)
	if err != nil {
		return err
	}
	turns, err := doubleturn.DetectResult(ctx, closes, valid, opts)
	if err != nil {
		return err
	}
	extrema, err := pivots.DetectResult(ctx, closes, valid, opts.Pivots)
	if err != nil {
		return err
	}
	if len(shapes.Shapes) != n {
		return fmt.Errorf("morphology shape mismatch")
	}
	var oraclePivots []pivots.Event
	for j := range closes {
		if e, ok := windowWitness(closes, valid, j, opts.Pivots); ok {
			oraclePivots = append(oraclePivots, e)
		}
	}
	if !slices.Equal(extrema.Events, oraclePivots) {
		return fmt.Errorf("pivot witness mismatch")
	}
	if len(turns.Events) != 2 || turns.Events[0].BreakAt != 25 || turns.Events[1].BreakAt != 53 {
		return fmt.Errorf("turn ledger mismatch")
	}
	for _, e := range turns.Events {
		for _, p := range []pivots.Event{e.Candidate.A, e.Candidate.B, e.Candidate.C} {
			if !slices.Contains(extrema.Events, p) || p.KnownAt > e.GeometryKnownAt {
				return fmt.Errorf("missing confirmed pivot witness")
			}
		}
	}
	// Prefix replay is deliberately exhaustive on this tiny engineered fixture;
	// the production pipeline would consume each bar once through its streams.
	for end := 0; end <= n; end++ {
		p, er := pivots.DetectResult(ctx, closes[:end], valid[:end], opts.Pivots)
		if er != nil {
			return er
		}
		t, er := doubleturn.DetectResult(ctx, closes[:end], valid[:end], opts)
		if er != nil {
			return er
		}
		np, nt := 0, 0
		for _, v := range extrema.Events {
			if v.KnownAt < int64(end) {
				np++
			}
		}
		for _, v := range turns.Events {
			if v.BreakAt < int64(end) {
				nt++
			}
		}
		if !slices.Equal(p.Events, extrema.Events[:np]) || !slices.Equal(t.Events, turns.Events[:nt]) {
			return fmt.Errorf("prefix leakage at %d", end)
		}
	}
	type evidence struct {
		atr          float64
		atrOK        bool
		upper, lower float64
		priorOK      bool
		gap          *fvg.Gap
	}
	joined := make([]evidence, n)
	gapCount := 0
	for lo := 0; lo < n; {
		if !valid[lo] {
			lo++
			continue
		}
		hi := lo + 1
		for hi < n && valid[hi] {
			hi++
		}
		a, er := atr.ComputePeriod(ctx, high[lo:hi], low[lo:hi], closes[lo:hi], periodATR)
		if er != nil {
			return er
		}
		d, er := donchian.ComputeExcludeCurrent(ctx, high[lo:hi], low[lo:hi], periodRange)
		if er != nil {
			return er
		}
		g, er := fvg.DetectDefault(ctx, high[lo:hi], low[lo:hi])
		if er != nil {
			return er
		}
		if len(a.TR) != hi-lo || len(a.ATR) != hi-lo || len(a.Valid) != hi-lo || len(d.Upper) != hi-lo || len(d.Lower) != hi-lo || len(d.Valid) != hi-lo {
			return fmt.Errorf("run shape mismatch")
		}
		// Independent reference: direct window scans, exact rational Wilder update
		// over the previous *published* ATR, and direct first/third range comparisons.
		var trSum, prev float64
		gi := 0
		for i := lo; i < hi; i++ {
			j := i - lo
			tr := high[i] - low[i]
			if j > 0 {
				tr = max(high[i], closes[i-1]) - min(low[i], closes[i-1])
			}
			if a.TR[j] != tr || a.Valid[j] != (j >= periodATR-1) || d.Valid[j] != (j >= periodRange) {
				return fmt.Errorf("range readiness mismatch at %d", i)
			}
			if j < periodATR {
				trSum += tr
			}
			if j == periodATR-1 {
				prev = trSum / periodATR
			} else if j >= periodATR {
				r := new(big.Rat).SetFloat64(prev)
				r.Mul(r, big.NewRat(periodATR-1, 1))
				r.Add(r, new(big.Rat).SetFloat64(tr))
				r.Quo(r, big.NewRat(periodATR, 1))
				prev, _ = r.Float64()
			}
			if a.Valid[j] && a.ATR[j] != prev {
				return fmt.Errorf("ATR oracle mismatch at %d", i)
			}
			if d.Valid[j] {
				u, l := high[i-periodRange], low[i-periodRange]
				for k := i - periodRange + 1; k < i; k++ {
					u = max(u, high[k])
					l = min(l, low[k])
				}
				if d.Upper[j] != u || d.Lower[j] != l {
					return fmt.Errorf("prior range mismatch at %d", i)
				}
			}
			joined[i] = evidence{atr: a.ATR[j], atrOK: a.Valid[j], upper: d.Upper[j], lower: d.Lower[j], priorOK: d.Valid[j]}
			if j < 2 {
				continue
			}
			var want fvg.Gap
			switch {
			case low[i] > high[i-2]:
				want = fvg.Gap{First: j - 2, Middle: j - 1, ConfirmedAt: j, Lower: high[i-2], Upper: low[i], Direction: fvg.Bullish}
			case high[i] < low[i-2]:
				want = fvg.Gap{First: j - 2, Middle: j - 1, ConfirmedAt: j, Lower: high[i], Upper: low[i-2], Direction: fvg.Bearish}
			default:
				continue
			}
			if gi >= len(g) || g[gi] != want {
				return fmt.Errorf("gap witness mismatch at %d", i)
			}
			event := g[gi]
			gi++
			event.First += lo
			event.Middle += lo
			event.ConfirmedAt += lo
			joined[i].gap = &event
			gapCount++
		}
		if gi != len(g) {
			return fmt.Errorf("unverified gap in run [%d,%d)", lo, hi)
		}
		lo = hi
	}
	fmt.Printf("grid slots=%d observed=%d missing=%d pivots=%d turns=%d gaps=%d\n", n, grid.Samples, grid.Gaps[0].MissingCount, len(extrema.Events), len(turns.Events), gapCount)
	for i, b := range bars {
		s := shapes.Shapes[i]
		if !valid[i] {
			if s != (candleshape.Shape{}) || joined[i].atrOK || joined[i].priorOK || joined[i].gap != nil {
				return fmt.Errorf("gap continuity at %d", i)
			}
			fmt.Printf("slot=%02d missing\n", i)
			continue
		}
		r := b.High - b.Low
		if !s.Valid || s.Defined != (r > 0) {
			return fmt.Errorf("shape flags at %d", i)
		}
		if r > 0 && (s.Body != math.Abs(b.Close-b.Open)/r || s.Upper != (b.High-max(b.Open, b.Close))/r || s.Lower != (min(b.Open, b.Close)-b.Low)/r) {
			return fmt.Errorf("shape witness at %d", i)
		}
		dir := int8(0)
		if b.Close > b.Open {
			dir = 1
		} else if b.Close < b.Open {
			dir = -1
		}
		if s.Direction != dir {
			return fmt.Errorf("direction at %d", i)
		}
		v := joined[i]
		atrText, priorText, shapeText := "NA", "NA", "flat"
		if v.atrOK {
			atrText = fmt.Sprintf("%.3f", v.atr)
		}
		if v.priorOK {
			priorText = fmt.Sprintf("%.1f/%.1f", v.lower, v.upper)
		}
		if s.Defined {
			shapeText = fmt.Sprintf("%.3f/%.3f/%.3f/%+d", s.Body, s.Upper, s.Lower, s.Direction)
		}
		fmt.Printf("slot=%02d at=%s close=%.1f shape=%s ATR=%s prior=%s", i, start.Add(time.Duration(i)*cadence+2*time.Second).Format("15:04:05"), b.Close, shapeText, atrText, priorText)
		for _, p := range extrema.Events {
			if p.KnownAt == int64(i) {
				fmt.Printf(" pivot=%d@%d", p.Kind, p.Index)
			}
		}
		for _, t := range turns.Events {
			if t.BreakAt == int64(i) {
				fmt.Printf(" turn=%d(%d,%d,%d) known=%d neck=%.1f", t.Candidate.Kind, t.Candidate.A.Index, t.Candidate.B.Index, t.Candidate.C.Index, t.GeometryKnownAt, t.Candidate.B.Value)
			}
		}
		if v.gap != nil {
			fmt.Printf(" FVG=%d[%d:%d] %.1f/%.1f", v.gap.Direction, v.gap.First, v.gap.ConfirmedAt, v.gap.Lower, v.gap.Upper)
		}
		fmt.Println()
	}
	fmt.Printf("prefixes=%d independent-run evidence verified\n", n+1)
	return nil
}

// Preserved regression from pivots_causal_replay.go.
func auditOriginalPivots() error {
	// Engineered USD close prices, five-minute UTC grid; not historical observations.
	prices := []float64{100, 101, 104, 103, 102, 99, 98, 100, 103, 105, 104, 102, math.NaN(), 101, 100, 97, 99, 101, 104, 102, 100, 99, 101, 103}
	mask := make([]bool, len(prices))
	for i := range mask {
		mask[i] = i != 12
	}
	opts := pivots.Options{Left: 2, Right: 2}
	batch, err := pivots.DetectResult(context.Background(), prices, mask, opts)
	if err != nil {
		return err
	}
	s, err := pivots.New(opts)
	if err != nil {
		return err
	}
	start := time.Date(2026, 1, 5, 9, 5, 0, 0, time.UTC)
	seen := 0
	for j, price := range prices {
		if j == 10 {
			// JSON round-trip demonstrates caller-owned v1 wire envelope payload.
			wire, err := json.Marshal(s.Snapshot())
			if err != nil {
				return err
			}
			var state pivots.State
			if err := json.Unmarshal(wire, &state); err != nil {
				return err
			}
			s, err = pivots.New(opts)
			if err != nil {
				return err
			}
			if err := s.Restore(state); err != nil {
				return err
			}
			fmt.Printf("restart next=%d tail=%d\n", state.Next, len(state.Tail))
		}
		e, ok, err := s.Push(price, mask[j])
		if err != nil {
			return err
		}
		want, expected := windowWitness(prices, mask, j, opts)
		if ok != expected || (ok && e != want) {
			return fmt.Errorf("independent window mismatch at %d: got %v want %v", j, e, want)
		}
		if !ok {
			continue
		}
		if e.KnownAt != int64(j) || seen >= len(batch.Events) || e != batch.Events[seen] {
			return fmt.Errorf("causal ledger mismatch at %d", j)
		}
		origin := start.Add(time.Duration(e.Index) * 5 * time.Minute)
		available := start.Add(time.Duration(e.KnownAt) * 5 * time.Minute)
		fmt.Printf("kind=%d index=%d known=%d close=%s available=%s value=%.0f\n", e.Kind, e.Index, e.KnownAt, origin.Format("15:04"), available.Format("15:04"), e.Value)
		seen++
	}
	if seen != len(batch.Events) || s.Snapshot().Next != int64(len(prices)) {
		return fmt.Errorf("incomplete replay: %d of %d events", seen, len(batch.Events))
	}
	fmt.Printf("PASS pivots: observations=%d events=%d\n", len(prices), seen)
	return nil
}

// windowWitness is a direct independent window check, not a deque copy.
func windowWitness(x []float64, valid []bool, j int, opts pivots.Options) (pivots.Event, bool) {
	i := j - opts.Right
	if i < opts.Left {
		return pivots.Event{}, false
	}
	hi, lo := true, true
	for k := i - opts.Left; k <= j; k++ {
		if !valid[k] {
			return pivots.Event{}, false
		}
		if k != i {
			hi = hi && x[i] > x[k]
			lo = lo && x[i] < x[k]
		}
	}
	var kind pivots.Kind
	if hi {
		kind = pivots.Peak
	} else if lo {
		kind = pivots.Trough
	} else {
		return pivots.Event{}, false
	}
	return pivots.Event{Kind: kind, Index: int64(i), KnownAt: int64(j), Value: x[i]}, true
}

// Preserved regression from doubleturn_scenario_surveillance.go.
func auditOriginalDoubleTurn() error {
	const checkpointAt = 25
	closes, valid, opts := structureFixture()
	ctx := context.Background()
	// Build the canonical batch result and independently specified expected decision coordinates.
	result, err := doubleturn.DetectResult(ctx, closes, valid, opts)
	if err != nil {
		return fmt.Errorf("batch: %w", err)
	}
	expected := []struct {
		kind               doubleturn.Kind
		a, b, c, known, at int64
		neck, price        float64
	}{{doubleturn.Top, 6, 12, 18, 23, 25, 92, 91}, {doubleturn.Bottom, 34, 40, 46, 51, 53, 108, 109}}
	if len(result.Events) != len(expected) {
		return fmt.Errorf("expected %d decisions, got %d", len(expected), len(result.Events))
	}
	for i, e := range result.Events {
		want := expected[i]
		if e.Candidate.Kind != want.kind || e.Candidate.A.Index != want.a || e.Candidate.B.Index != want.b || e.Candidate.C.Index != want.c || e.GeometryKnownAt != want.known || e.BreakAt != want.at || e.Candidate.B.Value != want.neck || e.BreakClose != want.price {
			return fmt.Errorf("decision %d differs from expected geometry: %+v", i, e)
		}
		// Independently check actual closes, adjacent availability and the strict crossing direction.
		j := e.BreakAt
		neck := e.Candidate.B.Value
		age := j - e.Candidate.C.KnownAt
		if age < 1 || age > opts.MaxWait || !valid[j-1] || !valid[j] || e.BreakClose != closes[j] {
			return fmt.Errorf("decision %d violates time or price availability", i)
		}
		top := e.Candidate.Kind == doubleturn.Top && closes[j-1] >= neck && closes[j] < neck
		bottom := e.Candidate.Kind == doubleturn.Bottom && closes[j-1] <= neck && closes[j] > neck
		if !top && !bottom {
			return fmt.Errorf("decision %d is not a strict crossing", i)
		}
	}
	// Capture the last valid close at a durability boundary, then restart with identical policy.
	live, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	for i := 0; i < checkpointAt; i++ {
		_, ok, err := live.Push(closes[i], valid[i])
		if err != nil {
			return err
		}
		if ok {
			return fmt.Errorf("premature event at %d", i)
		}
	}
	raw, err := json.Marshal(live.Snapshot())
	if err != nil {
		return err
	}
	var state doubleturn.State
	if err = json.Unmarshal(raw, &state); err != nil {
		return err
	}
	if state.PivotState.Next != checkpointAt || state.Active == nil || state.PrevClose != state.Active.B.Value {
		return fmt.Errorf("checkpoint did not preserve the awaiting candidate at a touch")
	}
	resumed, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	if err = resumed.Restore(state); err != nil {
		return err
	}
	// Compare every resumed publication to the independent batch event without re-emitting history.
	published := 0
	for j := checkpointAt; j < len(closes); j++ {
		e, ok, err := resumed.Push(closes[j], valid[j])
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		if published >= len(result.Events) || e != result.Events[published] {
			return fmt.Errorf("restart divergence at bar %d", j)
		}
		fmt.Printf("review kind=%d first=%d neck=%.2f geometry=%d decision=%d close=%.2f\n", e.Candidate.Kind, e.Candidate.A.Index, e.Candidate.B.Value, e.GeometryKnownAt, e.BreakAt, e.BreakClose)
		published++
	}
	if published != len(result.Events) || resumed.Snapshot().PivotState.Next != int64(len(closes)) {
		return fmt.Errorf("incomplete replay")
	}
	// Publication offsets and input identity belong to the service's durable envelope, not State.
	fmt.Printf("PASS doubleturn surveillance: bars=%d gap=%d checkpoint=%d events=%d\n", len(closes), 27, checkpointAt, published)
	return nil
}

// Preserved regression from candleshape_morphology_audit.go.
func auditOriginalMorphology() error {
	bars := []candleshape.Bar{
		{Open: 67120, High: 67200, Low: 66500, Close: 67160},
		{Open: 67160, High: 67400, Low: 67000, Close: 67380},
		{Open: math.NaN(), High: math.Inf(1)},
		{Open: 67380, High: 67380, Low: 67380, Close: 67380},
		{Open: 67380, High: 67400, Low: 66800, Close: 67350},
		{Open: 67350, High: 67600, Low: 67300, Close: 67550},
		{Open: 67550, High: 67600, Low: 67200, Close: 67300},
		{Open: 67300, High: 67330, Low: 66700, Close: 67310},
		{Open: 67310, High: 67500, Low: 67200, Close: 67450},
		{Open: 67450, High: 67500, Low: 67350, Close: 67400},
		{Open: 67400, High: 67420, Low: 67000, Close: 67410},
		{Open: 67410, High: 67500, Low: 67350, Close: 67490},
	}
	mask := []bool{true, true, false, true, true, true, true, true, true, true, true, true}
	ctx := context.Background()
	shapes, err := candleshape.Series(ctx, bars, mask)
	if err != nil {
		return err
	}
	if len(shapes) != len(bars) {
		return fmt.Errorf("lost source indices")
	}
	// Independent integer-valued fixture expectations, not another morphology kernel.
	expected := []int{0, 4, 7, 10}
	missing, flat, measurable, candidates, matured := 0, 0, 0, 0, 0
	var absoluteDelta float64
	for i, s := range shapes {
		if !mask[i] {
			if s != (candleshape.Shape{}) {
				return fmt.Errorf("slot %d not isolated", i)
			}
			missing++
			continue
		}
		if !s.Valid {
			return fmt.Errorf("slot %d lost availability", i)
		}
		if !s.Defined {
			if s != (candleshape.Shape{Valid: true}) {
				return fmt.Errorf("slot %d bad flat state", i)
			}
			flat++
			continue
		}
		measurable++
		if math.Abs(s.Body+s.Upper+s.Lower-1) > 2*(math.Nextafter(1, 2)-1) {
			return fmt.Errorf("slot %d bad proportions", i)
		}
		scalar, err := candleshape.Describe(bars[i])
		if err != nil {
			return err
		}
		if scalar != s {
			return fmt.Errorf("slot %d scalar parity", i)
		}
		if s.Lower < .60 || s.Body > .25 {
			continue
		}
		if candidates >= len(expected) || expected[candidates] != i {
			return fmt.Errorf("unexpected candidate %d", i)
		}
		candidates++
		if i+1 < len(bars) && mask[i+1] {
			delta := bars[i+1].Close - bars[i].Close
			absoluteDelta += math.Abs(delta)
			matured++
			fmt.Printf("candidate=%d direction=%+d label_at=%d delta=%+.0f\n", i, s.Direction, i+1, delta)
		}
	}
	if missing != 1 || flat != 1 || measurable != 10 || candidates != 4 || matured != 4 || absoluteDelta != 640 {
		return fmt.Errorf("fixture invariant mismatch: missing=%d flat=%d measurable=%d candidates=%d matured=%d absoluteDelta=%g", missing, flat, measurable, candidates, matured, absoluteDelta)
	}
	// Chunk replay: no state needs to be transferred between the two calls.
	for split := 0; split <= len(bars); split++ {
		left, err := candleshape.Series(ctx, bars[:split], mask[:split])
		if err != nil {
			return err
		}
		right, err := candleshape.Series(ctx, bars[split:], mask[split:])
		if err != nil {
			return err
		}
		for i, s := range append(left, right...) {
			if s != shapes[i] {
				return fmt.Errorf("chunk mismatch at %d/%d", split, i)
			}
		}
	}
	fmt.Printf("slots=%d missing=%d flat=%d measurable=%d\n", len(bars), missing, flat, measurable)
	fmt.Printf("candidates=%d matured=%d mean_abs_delta=%.2f\n", candidates, matured, absoluteDelta/float64(matured))
	fmt.Println("PASS candleshape morphology audit")
	return nil
}

func run() error {
	if err := auditSurveillance(context.Background()); err != nil {
		return fmt.Errorf("integrated surveillance: %w", err)
	}
	if err := auditOriginalPivots(); err != nil {
		return err
	}
	if err := auditOriginalDoubleTurn(); err != nil {
		return err
	}
	if err := auditOriginalMorphology(); err != nil {
		return err
	}
	fmt.Println("PASS market structure surveillance")
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// grid slots=55 observed=54 missing=1 pivots=6 turns=2 gaps=42
// slot=00 at=09:05:02 close=93.0 shape=flat ATR=NA prior=NA
// slot=01 at=09:10:02 close=94.0 shape=0.000/0.667/0.333/+0 ATR=NA prior=NA
// slot=02 at=09:15:02 close=95.0 shape=0.250/0.500/0.250/-1 ATR=NA prior=NA FVG=1[0:2] 93.0/94.5
// slot=03 at=09:20:02 close=97.0 shape=0.250/0.500/0.250/+1 ATR=1.875 prior=NA FVG=1[1:3] 95.0/96.0
// slot=04 at=09:25:02 close=99.0 shape=0.000/0.667/0.333/+0 ATR=2.156 prior=NA FVG=1[2:4] 96.5/98.5
// slot=05 at=09:30:02 close=102.0 shape=0.250/0.500/0.250/-1 ATR=2.742 prior=93.0/100.0 FVG=1[3:5] 98.0/101.5
// slot=06 at=09:35:02 close=105.0 shape=0.250/0.500/0.250/+1 ATR=3.057 prior=93.5/103.5 FVG=1[4:6] 100.0/104.0
// slot=07 at=09:40:02 close=103.0 shape=0.000/0.667/0.333/+0 ATR=2.917 prior=94.5/106.0
// slot=08 at=09:45:02 close=100.0 shape=0.250/0.500/0.250/-1 ATR=3.063 prior=96.0/106.0 FVG=2[6:8] 101.5/104.0
// slot=09 at=09:50:02 close=98.0 shape=0.250/0.500/0.250/+1 ATR=3.047 prior=98.5/106.0 FVG=2[7:9] 99.0/102.5
// slot=10 at=09:55:02 close=96.0 shape=0.000/0.667/0.333/+0 ATR=2.910 prior=97.0/106.0 FVG=2[8:10] 97.0/99.5
// slot=11 at=10:00:02 close=94.0 shape=0.250/0.500/0.250/-1 ATR=2.808 prior=95.5/106.0 pivot=1@6 FVG=2[9:11] 95.5/97.0
// slot=12 at=10:05:02 close=92.0 shape=0.250/0.500/0.250/+1 ATR=2.856 prior=93.5/104.0 FVG=2[10:12] 93.0/95.5
// slot=13 at=10:10:02 close=93.0 shape=0.000/0.667/0.333/+0 ATR=2.642 prior=91.0/101.5
// slot=14 at=10:15:02 close=95.0 shape=0.250/0.500/0.250/-1 ATR=2.856 prior=91.0/99.0 FVG=1[12:14] 93.0/94.5
// slot=15 at=10:20:02 close=98.0 shape=0.250/0.500/0.250/+1 ATR=3.142 prior=91.0/97.0 FVG=1[13:15] 94.0/97.0
// slot=16 at=10:25:02 close=100.0 shape=0.000/0.667/0.333/+0 ATR=3.107 prior=91.0/99.0 FVG=1[14:16] 96.5/99.5
// slot=17 at=10:30:02 close=102.0 shape=0.250/0.500/0.250/-1 ATR=3.205 prior=91.0/101.0 pivot=2@12 FVG=1[15:17] 99.0/101.5
// slot=18 at=10:35:02 close=104.0 shape=0.250/0.500/0.250/+1 ATR=3.154 prior=92.5/103.5 FVG=1[16:18] 101.0/103.0
// slot=19 at=10:40:02 close=102.0 shape=0.000/0.667/0.333/+0 ATR=2.990 prior=94.5/105.0
// slot=20 at=10:45:02 close=100.0 shape=0.250/0.500/0.250/-1 ATR=2.868 prior=97.0/105.0 FVG=2[18:20] 101.5/103.0
// slot=21 at=10:50:02 close=98.0 shape=0.250/0.500/0.250/+1 ATR=2.901 prior=99.5/105.0 FVG=2[19:21] 99.0/101.5
// slot=22 at=10:55:02 close=96.0 shape=0.000/0.667/0.333/+0 ATR=2.801 prior=97.0/105.0 FVG=2[20:22] 97.0/99.5
// slot=23 at=11:00:02 close=94.0 shape=0.250/0.500/0.250/-1 ATR=2.725 prior=95.5/105.0 pivot=1@18 FVG=2[21:23] 95.5/97.0
// slot=24 at=11:05:02 close=92.0 shape=0.250/0.500/0.250/+1 ATR=2.794 prior=93.5/103.0 FVG=2[22:24] 93.0/95.5
// slot=25 at=11:10:02 close=91.0 shape=0.000/0.667/0.333/+0 ATR=2.471 prior=91.0/101.5 turn=1(6,12,18) known=23 neck=92.0 FVG=2[23:25] 92.0/93.5
// slot=26 at=11:15:02 close=90.0 shape=0.250/0.500/0.250/-1 ATR=2.353 prior=90.5/99.0
// slot=27 missing
// slot=28 at=11:25:02 close=107.0 shape=0.000/0.667/0.333/+0 ATR=NA prior=NA
// slot=29 at=11:30:02 close=106.0 shape=0.250/0.500/0.250/-1 ATR=NA prior=NA
// slot=30 at=11:35:02 close=105.0 shape=0.250/0.500/0.250/+1 ATR=NA prior=NA FVG=2[28:30] 106.0/106.5
// slot=31 at=11:40:02 close=103.0 shape=0.000/0.667/0.333/+0 ATR=2.000 prior=NA FVG=2[29:31] 104.0/105.5
// slot=32 at=11:45:02 close=101.0 shape=0.250/0.500/0.250/-1 ATR=2.125 prior=NA FVG=2[30:32] 102.5/104.0
// slot=33 at=11:50:02 close=98.0 shape=0.250/0.500/0.250/+1 ATR=2.594 prior=100.5/108.0 FVG=2[31:33] 99.0/102.5
// slot=34 at=11:55:02 close=95.0 shape=0.000/0.667/0.333/+0 ATR=2.820 prior=97.0/107.5 FVG=2[32:34] 96.0/100.5
// slot=35 at=12:00:02 close=97.0 shape=0.250/0.500/0.250/-1 ATR=2.990 prior=94.5/106.0
// slot=36 at=12:05:02 close=100.0 shape=0.250/0.500/0.250/+1 ATR=3.243 prior=94.5/104.0 FVG=1[34:36] 96.0/99.0
// slot=37 at=12:10:02 close=102.0 shape=0.000/0.667/0.333/+0 ATR=3.182 prior=94.5/102.5 FVG=1[35:37] 98.5/101.5
// slot=38 at=12:15:02 close=104.0 shape=0.250/0.500/0.250/-1 ATR=3.262 prior=94.5/103.0 FVG=1[36:38] 101.0/103.5
// slot=39 at=12:20:02 close=106.0 shape=0.250/0.500/0.250/+1 ATR=3.196 prior=94.5/105.5 pivot=2@34 FVG=1[37:39] 103.0/105.0
// slot=40 at=12:25:02 close=108.0 shape=0.000/0.667/0.333/+0 ATR=3.147 prior=96.5/107.0 FVG=1[38:40] 105.5/107.5
// slot=41 at=12:30:02 close=107.0 shape=0.250/0.500/0.250/-1 ATR=2.860 prior=99.0/109.0
// slot=42 at=12:35:02 close=105.0 shape=0.250/0.500/0.250/+1 ATR=2.895 prior=101.5/109.0 FVG=2[40:42] 106.0/107.5
// slot=43 at=12:40:02 close=102.0 shape=0.000/0.667/0.333/+0 ATR=3.046 prior=103.5/109.0 FVG=2[41:43] 103.0/106.5
// slot=44 at=12:45:02 close=100.0 shape=0.250/0.500/0.250/-1 ATR=2.910 prior=101.5/109.0 FVG=2[42:44] 101.5/104.0
// slot=45 at=12:50:02 close=98.0 shape=0.250/0.500/0.250/+1 ATR=2.932 prior=99.5/109.0 pivot=1@40 FVG=2[43:45] 99.0/101.5
// slot=46 at=12:55:02 close=96.0 shape=0.000/0.667/0.333/+0 ATR=2.824 prior=97.0/108.5 FVG=2[44:46] 97.0/99.5
// slot=47 at=13:00:02 close=98.0 shape=0.250/0.500/0.250/-1 ATR=2.993 prior=95.5/106.0
// slot=48 at=13:05:02 close=100.0 shape=0.250/0.500/0.250/+1 ATR=2.995 prior=95.5/103.0 FVG=1[46:48] 97.0/99.0
// slot=49 at=13:10:02 close=102.0 shape=0.000/0.667/0.333/+0 ATR=2.996 prior=95.5/101.5 FVG=1[47:49] 99.5/101.5
// slot=50 at=13:15:02 close=104.0 shape=0.250/0.500/0.250/-1 ATR=3.122 prior=95.5/103.0 FVG=1[48:50] 101.0/103.5
// slot=51 at=13:20:02 close=106.0 shape=0.250/0.500/0.250/+1 ATR=3.092 prior=95.5/105.5 pivot=2@46 FVG=1[49:51] 103.0/105.0
// slot=52 at=13:25:02 close=108.0 shape=0.000/0.667/0.333/+0 ATR=3.069 prior=97.5/107.0 FVG=1[50:52] 105.5/107.5
// slot=53 at=13:30:02 close=109.0 shape=0.250/0.500/0.250/-1 ATR=2.927 prior=99.0/109.0 turn=2(34,40,46) known=51 neck=108.0 FVG=1[51:53] 107.0/108.5
// slot=54 at=13:35:02 close=110.0 shape=0.250/0.500/0.250/+1 ATR=2.695 prior=101.5/110.5
// prefixes=56 independent-run evidence verified
// kind=1 index=2 known=4 close=09:15 available=09:25 value=104
// kind=2 index=6 known=8 close=09:35 available=09:45 value=98
// restart next=10 tail=4
// kind=1 index=9 known=11 close=09:50 available=10:00 value=105
// kind=2 index=15 known=17 close=10:20 available=10:30 value=97
// kind=1 index=18 known=20 close=10:35 available=10:45 value=104
// kind=2 index=21 known=23 close=10:50 available=11:00 value=99
// PASS pivots: observations=24 events=6
// review kind=1 first=6 neck=92.00 geometry=23 decision=25 close=91.00
// review kind=2 first=34 neck=108.00 geometry=51 decision=53 close=109.00
// PASS doubleturn surveillance: bars=55 gap=27 checkpoint=25 events=2
// candidate=0 direction=+1 label_at=1 delta=+220
// candidate=4 direction=-1 label_at=5 delta=+200
// candidate=7 direction=+1 label_at=8 delta=+140
// candidate=10 direction=+1 label_at=11 delta=+80
// slots=12 missing=1 flat=1 measurable=10
// candidates=4 matured=4 mean_abs_delta=160.00
// PASS candleshape morphology audit
// PASS market structure surveillance
