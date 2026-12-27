// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore_test provides independent rational reference calculations.
// This file deliberately avoids binary64 decoding, scaled integer arithmetic and reflection.
package forecastscore_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/forecastscore"
)

// fullRow creates a fully observed aligned opportunity, without interpreting a zero as missing.
func fullRow(model, baseline float64, event bool) forecastscore.BinaryRow {
	return forecastscore.BinaryRow{Model: model, Baseline: baseline, Event: event,
		ModelValid: true, BaselineValid: true, EventValid: true}
}

// goldenRows extends the four mathematical witnesses with five independent mask patterns.
func goldenRows() []forecastscore.BinaryRow {
	return []forecastscore.BinaryRow{
		fullRow(0, .5, false), fullRow(.5, .5, true), fullRow(.5, .5, false), fullRow(1, .5, true),
		{Model: .9, ModelValid: true, Baseline: math.NaN(), EventValid: true},
		{Model: math.Inf(1), Baseline: .1, BaselineValid: true, EventValid: true, Event: true},
		{Model: .25, Baseline: .75, ModelValid: true, BaselineValid: true},
		{Model: -9, Baseline: 9, EventValid: true, Event: true},
		{Model: math.NaN(), Baseline: math.NaN()},
	}
}

// referenceSide stores exact rational sums and separate occupancy counters.
// All operations use Rat directly, independently of the production grid.
type referenceSide struct {
	sum, squared   big.Rat
	bins           []big.Rat
	boundaries     []big.Rat
	counts, events []int
}

// newReferenceSide allocates a reference histogram before any Rat is populated.
func newReferenceSide(bins int) *referenceSide {
	// Precompute exact rational edges once; the oracle still searches them sequentially.
	s := &referenceSide{bins: make([]big.Rat, bins), boundaries: make([]big.Rat, bins-1),
		counts: make([]int, bins), events: make([]int, bins)}
	for j := range s.boundaries {
		s.boundaries[j].SetFrac64(int64(j+1), int64(bins))
	}
	return s
}

// addReference evaluates one known probability by sequential rational boundary comparisons.
// Time O(b) per row intentionally favors independence over production performance.
func (s *referenceSide) addReference(p float64, event bool) {
	// SetFloat64 recovers the exact rational value without a bit-level decoder.
	q := new(big.Rat).SetFloat64(p)
	s.sum.Add(&s.sum, q)
	// Use the signed residual and its rational square, not a grid-scaled integer.
	delta := new(big.Rat).Set(q)
	if event {
		delta.Sub(delta, big.NewRat(1, 1))
	}
	s.squared.Add(&s.squared, delta.Mul(delta, delta))
	// Locate the first strictly greater rational right boundary; equality moves right.
	j := 0
	for j < len(s.boundaries) && q.Cmp(&s.boundaries[j]) >= 0 {
		j++
	}
	s.bins[j].Add(&s.bins[j], q)
	s.counts[j]++
	if event {
		s.events[j]++
	}
}

// ratFloat independently publishes one rational; canonicalize negative underflow to +0.
func ratFloat(q *big.Rat) float64 {
	v, _ := q.Float64()
	if v == 0 {
		return 0
	}
	return v
}

// ratMean divides by the exact positive integer denominator without modifying q.
func ratMean(q *big.Rat, n int) float64 {
	return ratFloat(new(big.Rat).Quo(q, big.NewRat(int64(n), 1)))
}

// referenceReport constructs an independent exact calibration numerator and publishes each ratio.
func referenceReport(s *referenceSide, paired int) forecastscore.Report {
	out := forecastscore.Report{Bins: make([]forecastscore.Bin, len(s.bins))}
	if paired == 0 {
		return out
	}
	out.Mean = ratMean(&s.sum, paired)
	out.Brier = ratMean(&s.squared, paired)
	var ece big.Rat
	for j, count := range s.counts {
		if count == 0 {
			continue
		}
		h := s.events[j]
		out.Bins[j] = forecastscore.Bin{Count: count, Events: h, Defined: true,
			Mean: ratMean(&s.bins[j], count), Observed: ratFloat(big.NewRat(int64(h), int64(count)))}
		d := new(big.Rat).Sub(&s.bins[j], big.NewRat(int64(h), 1))
		ece.Add(&ece, d.Abs(d))
	}
	out.ECE = ratMean(&ece, paired)
	return out
}

// oracle calculates the entire public contract for prevalidated rows using independent masks.
// It reads numeric/event fields only for the full intersection; validation has separate tests.
func oracle(rows []forecastscore.BinaryRow, bins int) forecastscore.Result {
	out := forecastscore.Result{Rows: len(rows), Included: make([]bool, len(rows))}
	model, base := newReferenceSide(bins), newReferenceSide(bins)
	for i := range rows {
		r := &rows[i]
		if r.ModelValid {
			out.Models++
		}
		if r.BaselineValid {
			out.Baselines++
		}
		if r.EventValid {
			out.Targets++
		}
		if r.ModelValid && r.EventValid {
			out.ModelTargets++
		}
		if r.BaselineValid && r.EventValid {
			out.BaselineTargets++
		}
		out.Included[i] = r.ModelValid && r.BaselineValid && r.EventValid
		if out.Included[i] {
			out.Paired++
			if r.Event {
				out.Events++
			}
			model.addReference(r.Model, r.Event)
			base.addReference(r.Baseline, r.Event)
		}
	}
	out.Defined = out.Paired != 0
	out.Model, out.Baseline = referenceReport(model, out.Paired), referenceReport(base, out.Paired)
	if out.Defined {
		out.Observed = ratFloat(big.NewRat(int64(out.Events), int64(out.Paired)))
		out.Gain = ratMean(new(big.Rat).Sub(&base.squared, &model.squared), out.Paired)
	}
	return out
}

// mustErrorIs verifies error classification without using diagnostic text as protocol.
func mustErrorIs(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error=%v want errors.Is(...,%v)", got, want)
	}
}

// mustEqualFloat compares binary64 bits, including signed zero and all subnormal values.
func mustEqualFloat(t *testing.T, got, want float64, field string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %.17g (%016x), want %.17g (%016x)", field, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// mustEqualReport compares scalar bits, bin lengths/nil state and every bin field.
func mustEqualReport(t *testing.T, got, want forecastscore.Report) {
	t.Helper()
	mustEqualFloat(t, got.Mean, want.Mean, "Mean")
	mustEqualFloat(t, got.Brier, want.Brier, "Brier")
	mustEqualFloat(t, got.ECE, want.ECE, "ECE")
	if (got.Bins == nil) != (want.Bins == nil) || len(got.Bins) != len(want.Bins) {
		t.Fatal("bin shape mismatch")
	}
	for j, g := range got.Bins {
		w := want.Bins[j]
		if g.Count != w.Count || g.Events != w.Events || g.Defined != w.Defined {
			t.Fatalf("bin %d: got %+v, want %+v", j, g, w)
		}
		mustEqualFloat(t, g.Mean, w.Mean, "Bin.Mean")
		mustEqualFloat(t, g.Observed, w.Observed, "Bin.Observed")
	}
}

// mustEqualResult compares every published field, including nil versus empty slices.
func mustEqualResult(t *testing.T, got, want forecastscore.Result) {
	t.Helper()
	g := [8]int{got.Rows, got.Models, got.Baselines, got.Targets, got.ModelTargets, got.BaselineTargets, got.Paired, got.Events}
	w := [8]int{want.Rows, want.Models, want.Baselines, want.Targets, want.ModelTargets, want.BaselineTargets, want.Paired, want.Events}
	if g != w || got.Defined != want.Defined {
		t.Fatalf("coverage: got %v/%t want %v/%t", g, got.Defined, w, want.Defined)
	}
	mustEqualFloat(t, got.Observed, want.Observed, "Observed")
	mustEqualFloat(t, got.Gain, want.Gain, "Gain")
	mustEqualReport(t, got.Model, want.Model)
	mustEqualReport(t, got.Baseline, want.Baseline)
	if (got.Included == nil) != (want.Included == nil) || len(got.Included) != len(want.Included) {
		t.Fatal("Included shape mismatch")
	}
	for i, included := range got.Included {
		if included != want.Included[i] {
			t.Fatalf("Included[%d]=%t want %t", i, included, want.Included[i])
		}
	}
}

// mustScore exercises the public facade and fails the owning test on unexpected errors.
func mustScore(t *testing.T, rows []forecastscore.BinaryRow, bins int) forecastscore.Result {
	t.Helper()
	result, err := forecastscore.ScoreBinary(context.Background(), rows, bins)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

// pollContext cancels a real underlying context at a deterministic Err checkpoint.
// One synchronous scoring call owns calls; no wall-clock timing is involved.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

// Err advances the logical checkpoint and cancels once at the configured ordinal.
func (p *pollContext) Err() error {
	p.calls++
	if p.calls == p.at {
		p.cancel()
	}
	return p.Context.Err()
}
