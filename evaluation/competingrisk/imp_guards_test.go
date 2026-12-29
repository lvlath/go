// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk_test protects admission, numerical transitions and API projections.
// Invalid private numerical states are injected only through test-build bridges.
package competingrisk_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/competingrisk"
)

// TestWrappers requires canonical error precedence and exact support projections.
func TestWrappers(t *testing.T) {
	ctx := context.Background()
	rows := golden()
	curve := estimate(t, rows)
	for _, tick := range []int64{-1, 0, 1, 4, 5, math.MaxInt64} {
		want, available := curve.At(tick)
		got, ok, err := competingrisk.EstimateAt(ctx, rows, len(rows), tick)
		if err != nil || got != want || ok != available {
			t.Fatalf("tick %d: got %+v/%t/%v; want %+v/%t", tick, got, ok, err, want, available)
		}
	}
	p, err := competingrisk.EstimateFinal(ctx, rows, len(rows))
	if err != nil || p != curve.Points[len(curve.Points)-1] {
		t.Fatal(p, err)
	}
	// An unsupported query cannot hide a malformed input row.
	bad := []competingrisk.Subject{row(0, competingrisk.First), row(-1, 0)}
	if p, ok, err := competingrisk.EstimateAt(ctx, bad, len(bad), -1); p != (competingrisk.Point{}) || ok || !errors.Is(err, competingrisk.ErrTime) {
		t.Fatal(p, ok, err)
	}
	if p, err := competingrisk.EstimateFinal(ctx, bad, len(bad)); p != (competingrisk.Point{}) || !errors.Is(err, competingrisk.ErrTime) {
		t.Fatal(p, err)
	}
}

// TestTransitionGuards exercises the real private transition rather than removing defensive branches.
func TestTransitionGuards(t *testing.T) {
	for _, v := range []struct {
		name      string
		y         int
		s, f1, f2 float64
		p         competingrisk.Point
		m         int
	}{
		{"no risk", 0, 1, 0, 0, competingrisk.Point{FirstCount: 1}, 1},
		{"negative first", 1, 1, 0, 0, competingrisk.Point{FirstCount: -1}, 1},
		{"first overflow", 1, 1, 0, 0, competingrisk.Point{FirstCount: math.MaxInt}, 1},
		{"negative second", 1, 1, 0, 0, competingrisk.Point{SecondCount: -1}, 1},
		{"second overflow", 1, 1, 0, 0, competingrisk.Point{FirstCount: 1, SecondCount: math.MaxInt}, 1},
		{"negative censor", 1, 1, 0, 0, competingrisk.Point{Censored: -1}, 1},
		{"censor overflow", 1, 1, 0, 0, competingrisk.Point{FirstCount: 1, Censored: math.MaxInt}, 1},
		{"empty group", 1, 1, 0, 0, competingrisk.Point{}, 1},
		{"first underflow", 3, math.SmallestNonzeroFloat64, 0, 0, competingrisk.Point{FirstCount: 1}, 1},
		{"second underflow", 3, math.SmallestNonzeroFloat64, 0, 0, competingrisk.Point{SecondCount: 1}, 1},
		{"survival underflow", 3, math.SmallestNonzeroFloat64, 0, 0, competingrisk.Point{FirstCount: 2}, 1},
		{"invalid balance", 2, 1, .4, 0, competingrisk.Point{FirstCount: 1}, 1},
		{"invalid accumulator", 1, 1, math.Inf(1), 0, competingrisk.Point{FirstCount: 1}, 1},
	} {
		t.Run(v.name, func(t *testing.T) {
			p, err := competingrisk.AdvanceForTest(v.y, v.s, v.f1, v.f2, v.p, v.m)
			if p != (competingrisk.Point{}) || !errors.Is(err, competingrisk.ErrNumeric) {
				t.Fatalf("invalid state published %+v, %v", p, err)
			}
		})
	}
	for _, m := range []int{0, 2} {
		if p, err := competingrisk.TestBuild(context.Background(), []competingrisk.Subject{row(1, competingrisk.First)}, m); p != nil || !errors.Is(err, competingrisk.ErrNumeric) {
			t.Fatal(p, err)
		}
	}
	for _, operands := range [][2]float64{{-1, -1}, {0, math.Inf(1)}, {math.NaN(), 0}} {
		if _, err := competingrisk.TestProduct(operands[0], operands[1]); !errors.Is(err, competingrisk.ErrNumeric) {
			t.Fatal(operands, err)
		}
	}
}

// TestNumericTolerance checks the inclusive residual boundary and group, not row, scaling.
func TestNumericTolerance(t *testing.T) {
	const epsilon = 0x1p-52
	for _, m := range []int{1, 3, 1000} {
		boundary := 1 + 32*float64(m+1)*epsilon
		if err := competingrisk.TestNumeric(boundary, 0, 0, m); err != nil {
			t.Fatalf("inclusive tolerance m=%d: %v", m, err)
		}
		if err := competingrisk.TestNumeric(math.Nextafter(boundary, math.Inf(1)), 0, 0, m); !errors.Is(err, competingrisk.ErrNumeric) {
			t.Fatalf("excess tolerance m=%d: %v", m, err)
		}
	}
	for _, pair := range [][2]int{{-1, 160}, {0, -1}} {
		if err := competingrisk.TestPayload(pair[0], pair[1]); !errors.Is(err, competingrisk.ErrBudget) {
			t.Fatal(pair, err)
		}
	}
}

// TestExtremeSupportAndOwnership anchors full signed-duration support and detached storage.
func TestExtremeSupportAndOwnership(t *testing.T) {
	rows := []competingrisk.Subject{row(math.MaxInt64, competingrisk.Censor), row(4, competingrisk.First), row(0, competingrisk.Second)}
	original := slices.Clone(rows)
	first := estimate(t, rows)
	second := estimate(t, rows)
	if !slices.Equal(rows, original) || !slices.Equal(first.Points, second.Points) || cap(first.Points) != len(first.Points) {
		t.Fatal("source or output capacity")
	}
	p, ok := first.At(math.MaxInt64)
	if !ok || p.Time != math.MaxInt64 || p.Censored != 1 {
		t.Fatal(p, ok)
	}
	before, ok := first.At(math.MaxInt64 - 1)
	if !ok || before.Time != 4 || math.Float64bits(before.Survival) != math.Float64bits(p.Survival) {
		t.Fatal(before, p)
	}
	first.Points[0] = competingrisk.Point{}
	if second.Points[0].AtRisk != 3 {
		t.Fatal("aliased results")
	}
}

// TestFullObservationAndRiskBound checks telescoping survival and empirical terminal incidence.
func TestFullObservationAndRiskBound(t *testing.T) {
	rows := make([]competingrisk.Subject, 4097)
	for i := range rows {
		rows[i] = row(int64(len(rows)-i), competingrisk.First)
		if i%3 == 0 {
			rows[i].Cause = competingrisk.Second
		}
	}
	curve := estimate(t, rows)
	first, second := 0, 0
	for _, p := range curve.Points {
		first += p.FirstCount
		second += p.SecondCount
		closeTo(t, p.FirstCIF, float64(first)/float64(len(rows)))
		closeTo(t, p.SecondCIF, float64(second)/float64(len(rows)))
		closeTo(t, p.Survival, float64(len(rows)-first-second)/float64(len(rows)))
	}
	if math.Float64bits(curve.Points[len(rows)-1].Survival) != 0 {
		t.Fatal("nonpositive-zero absorption")
	}
}

// FuzzEstimateAdmission checks arbitrary encoded rows against explicit admission precedence.
// The valid projection also compares complete curves to the independent rational matrix oracle.
func FuzzEstimateAdmission(f *testing.F) {
	// Include empty, tied, malformed, and mixed-cause seeds in ordinary and race test runs.
	f.Add([]byte{}, false, 1)
	f.Add([]byte{0x01, 0x12, 0x13, 0x21}, false, 4)
	f.Add([]byte{0xf0, 0x12}, false, 2)
	f.Add([]byte{0x04, 0xf1}, false, 2)
	f.Add([]byte{0x01, 0x02, 0x03, 0xff}, true, 4)
	f.Add([]byte{0x11}, false, 0)
	f.Fuzz(func(t *testing.T, data []byte, normalize bool, budget int) {
		// Bound the oracle's work independently of the caller-controlled byte sequence.
		const maxFixtureRows = 32
		if len(data) > maxFixtureRows {
			data = data[:maxFixtureRows]
		}
		rows := make([]competingrisk.Subject, len(data))
		for i, b := range data {
			// Interpret the upper nibble as a signed tick and lower nibble as a cause.
			duration := int64(int8(b) >> 4)
			cause := competingrisk.Cause(b & 0x0f)
			if normalize {
				// Exercise a separate fully valid projection for stronger arithmetic exploration.
				duration = int64(b >> 2)
				cause = competingrisk.Cause(b%3 + 1)
			}
			rows[i] = row(duration, cause)
		}
		// Predict the first admission error without calling production validation helpers.
		var want error
		switch {
		case budget < 1 || budget > 10_000_000 || len(rows) > budget:
			want = competingrisk.ErrBudget
		case len(rows) == 0:
			want = competingrisk.ErrEmpty
		default:
			for _, r := range rows {
				if r.Duration < 0 {
					want = competingrisk.ErrTime
					break
				}
				if r.Cause < competingrisk.First || r.Cause > competingrisk.Censor {
					want = competingrisk.ErrCause
					break
				}
			}
		}
		original := slices.Clone(rows)
		curve, err := competingrisk.Estimate(context.Background(), rows, budget)
		if !slices.Equal(rows, original) {
			t.Fatal("source mutated")
		}
		if want != nil {
			if curve != nil || !errors.Is(err, want) {
				t.Fatalf("admission got %v, %v; want %v", curve, err, want)
			}
			return
		}
		if err != nil || curve == nil || curve.Initial != len(rows) {
			t.Fatalf("valid cohort rejected: %v, %v", curve, err)
		}
		points := oracle(original)
		if len(curve.Points) != len(points) {
			t.Fatal("wrong support length")
		}
		for i, p := range points {
			compare(t, curve.Points[i], p)
		}
	})
}
