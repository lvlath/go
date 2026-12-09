// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File oracle_test.go compares two independent exact references with public results.
// AI-Hints: do not reuse production fixed-width arithmetic or rounded row traces.
package pairedloss_test

import (
	"context"
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

func canonical(v float64) float64 {
	if v == 0 {
		return 0
	}
	return v
}
func ratRound(r *big.Rat) float64 { v, _ := r.Float64(); return canonical(v) }
func ratLoss(y, x float64) *big.Rat {
	return new(big.Rat).Abs(new(big.Rat).Sub(new(big.Rat).SetFloat64(y), new(big.Rat).SetFloat64(x)))
}
func ratio(n, d uint64) *big.Rat {
	return new(big.Rat).SetFrac(new(big.Int).SetUint64(n), new(big.Int).SetUint64(d))
}

// oracleRat treats each finite input as an exact rational and rounds only public values.
func oracleRat(rows []pairedloss.Row) (pairedloss.Result, bool, bool) {
	out := pairedloss.Result{RowDelta: make([]float64, len(rows)), Paired: make([]bool, len(rows))}
	sm, sb := new(big.Rat), new(big.Rat)
	rowOK := true
	for i, r := range rows {
		out.Scheduled++
		if r.ActualValid {
			out.ActualCount++
		}
		if r.ModelValid {
			out.ModelCount++
		}
		if r.BaselineValid {
			out.BaselineCount++
		}
		if !(r.ActualValid && r.ModelValid && r.BaselineValid) {
			continue
		}
		out.PairedCount++
		out.Paired[i] = true
		m, b := ratLoss(r.Actual, r.Model), ratLoss(r.Actual, r.Baseline)
		sm.Add(sm, m)
		sb.Add(sb, b)
		out.RowDelta[i] = ratRound(new(big.Rat).Sub(b, m))
		rowOK = rowOK && !math.IsInf(out.RowDelta[i], 0)
	}
	if out.ActualCount != 0 {
		out.CoverageDefined = true
		out.Coverage = ratRound(ratio(out.PairedCount, out.ActualCount))
	}
	if out.PairedCount != 0 {
		out.LossDefined = true
		p := new(big.Rat).SetUint64(out.PairedCount)
		out.ModelMAE = ratRound(new(big.Rat).Quo(sm, p))
		out.BaseMAE = ratRound(new(big.Rat).Quo(sb, p))
		out.Gain = ratRound(new(big.Rat).Quo(new(big.Rat).Sub(sb, sm), p))
	}
	sumOK := !math.IsInf(out.ModelMAE, 0) && !math.IsInf(out.BaseMAE, 0) && !math.IsInf(out.Gain, 0)
	return out, rowOK, sumOK
}

// floatOracleRound uses independent arbitrary-width integer sums and 2304-bit
// quotient evaluation. In dyadic units the maximum magnitude is < 2^2163;
// its absolute approximation error is < 2^-140 units. A non-tie rational with
// denominator <= 2^64-1 is at least 1/(2*denominator) > 2^-65 units from
// every binary64 midpoint. Exact midpoints are dyadic and fit the precision.
// Thus the final Float64 conversion cannot cross a midpoint or alter a tie.
func floatOracleRound(n *big.Int, d uint64, scale int) float64 {
	f := new(big.Float).SetPrec(widePrecision).SetInt(n)
	f.Quo(f, new(big.Float).SetPrec(widePrecision).SetUint64(d))
	f.SetMantExp(f, scale)
	v, _ := f.Float64()
	return canonical(v)
}

func oracleInteger(rows []pairedloss.Row) (pairedloss.Result, []byte) {
	out := pairedloss.Result{RowDelta: make([]float64, len(rows)), Paired: make([]bool, len(rows))}
	model, base := new(big.Int), new(big.Int)
	for i, r := range rows {
		out.Scheduled++
		if r.ActualValid {
			out.ActualCount++
		}
		if r.ModelValid {
			out.ModelCount++
		}
		if r.BaselineValid {
			out.BaselineCount++
		}
		if !(r.ActualValid && r.ModelValid && r.BaselineValid) {
			continue
		}
		out.PairedCount++
		out.Paired[i] = true
		actual := exactUnits(r.Actual)
		m := new(big.Int).Abs(new(big.Int).Sub(exactUnits(r.Model), actual))
		b := new(big.Int).Abs(new(big.Int).Sub(exactUnits(r.Baseline), actual))
		model.Add(model, m)
		base.Add(base, b)
		out.RowDelta[i] = floatOracleRound(new(big.Int).Sub(b, m), 1, -dyadicScale)
	}
	if out.ActualCount != 0 {
		out.CoverageDefined = true
		out.Coverage = floatOracleRound(new(big.Int).SetUint64(out.PairedCount), out.ActualCount, 0)
	}
	if out.PairedCount != 0 {
		out.LossDefined = true
		out.ModelMAE = floatOracleRound(model, out.PairedCount, -dyadicScale)
		out.BaseMAE = floatOracleRound(base, out.PairedCount, -dyadicScale)
		out.Gain = floatOracleRound(new(big.Int).Sub(base, model), out.PairedCount, -dyadicScale)
	}
	counts := [5]uint64{out.Scheduled, out.ActualCount, out.ModelCount, out.BaselineCount, out.PairedCount}
	return out, makeFrame(counts, model, base)
}

func verifyOracles(t *testing.T, rows []pairedloss.Row) {
	t.Helper()
	want, rowOK, sumOK := oracleRat(rows)
	independent, frame := oracleInteger(rows)
	mustResult(t, independent, want)
	got, err := scoreColumns(context.Background(), rows)
	if !rowOK || !sumOK {
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustResult(t, got, pairedloss.Result{})
	} else {
		mustOK(t, err)
		mustResult(t, got, want)
	}
	a := fold(t, rows)
	mustState(t, &a, frame)
	s, err := a.Summary()
	if !sumOK {
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustSummary(t, s, pairedloss.Summary{})
	} else {
		mustOK(t, err)
		mustSummary(t, s, want.Summary)
	}
	// The summary-only facades admit the same exact state even when a trace overflows.
	summary, err := pairedloss.SummarizeRows(context.Background(), rows)
	if sumOK {
		mustOK(t, err)
		mustSummary(t, summary, want.Summary)
	} else {
		mustErrorIs(t, err, pairedloss.ErrRange)
		mustSummary(t, summary, pairedloss.Summary{})
	}
	var chunked pairedloss.Accumulator
	mustOK(t, chunked.AddRows(context.Background(), rows))
	mustState(t, &chunked, frame)
	// The independent integer frame must restore, including overflowing summaries.
	var restored pairedloss.Accumulator
	mustOK(t, restored.UnmarshalBinary(frame))
	mustState(t, &restored, frame)
}

func randomFinite(r *rand.Rand) float64 {
	for {
		v := math.Float64frombits(r.Uint64())
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			return v
		}
	}
}

func TestDeterministicExactOracles(t *testing.T) {
	rng := rand.New(rand.NewSource(randomSeed))
	const trials = 420
	const maxRows = 25
	extremes := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, math.MaxFloat64, -math.MaxFloat64, 1, -1, math.Ldexp(1, 54), math.Ldexp(1, -1022), math.Nextafter(1, 2)}
	for trial := 0; trial < trials; trial++ {
		rows := make([]pairedloss.Row, rng.Intn(maxRows))
		for i := range rows {
			r := allValid(randomFinite(rng), randomFinite(rng), randomFinite(rng))
			if trial%3 == 0 {
				r.Actual = extremes[rng.Intn(len(extremes))]
				r.Model = extremes[rng.Intn(len(extremes))]
				r.Baseline = extremes[rng.Intn(len(extremes))]
			}
			if trial%4 != 0 {
				r.ActualValid = rng.Intn(4) != 0
				r.ModelValid = rng.Intn(4) != 0
				r.BaselineValid = rng.Intn(4) != 0
			}
			if !r.ActualValid {
				r.Actual = math.NaN()
			}
			if !r.ModelValid {
				r.Model = math.Inf(1)
			}
			if !r.BaselineValid {
				r.Baseline = math.Inf(-1)
			}
			rows[i] = r
		}
		verifyOracles(t, rows)
	}
}

func FuzzPairedlossExact(f *testing.F) {
	// The native fuzzer explores raw binary64 encodings and independent validity bits.
	f.Add(uint64(0), math.Float64bits(1), math.Float64bits(2), uint8(7))
	f.Add(math.Float64bits(-math.MaxFloat64), math.Float64bits(math.MaxFloat64), uint64(0), uint8(7))
	f.Add(math.Float64bits(math.NaN()), uint64(1), uint64(2), uint8(6))
	f.Fuzz(func(t *testing.T, y, m, b uint64, mask uint8) {
		r := pairedloss.Row{Actual: math.Float64frombits(y), Model: math.Float64frombits(m), Baseline: math.Float64frombits(b), ActualValid: mask&1 != 0, ModelValid: mask&2 != 0, BaselineValid: mask&4 != 0}
		invalid := r.ActualValid && (math.IsNaN(r.Actual) || math.IsInf(r.Actual, 0)) || r.ModelValid && (math.IsNaN(r.Model) || math.IsInf(r.Model, 0)) || r.BaselineValid && (math.IsNaN(r.Baseline) || math.IsInf(r.Baseline, 0))
		rows := []pairedloss.Row{allValid(0, 1, 2), r}
		if invalid {
			got, err := pairedloss.ScoreRows(context.Background(), rows)
			mustErrorIs(t, err, pairedloss.ErrValue)
			mustResult(t, got, pairedloss.Result{})
			return
		}
		verifyOracles(t, rows)
	})
}
