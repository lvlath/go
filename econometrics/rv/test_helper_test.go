// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv_test checks the public variation contract without private exports.
// This file owns independent rational references and typed assertion helpers.
package rv_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/econometrics/rv"
)

// grid constructs one admitted unit-cadence row for each supplied finite return.
func grid(xs ...float64) []rv.Observation {
	r := make([]rv.Observation, len(xs))
	for i, x := range xs {
		r[i] = rv.Observation{EndNS: int64(i + 1), LogReturn: x, Valid: true}
	}
	return r
}

// run requires a complete successful result and preserves the caller fixture.
func run(t *testing.T, r []rv.Observation, w int) *rv.VariationResult {
	t.Helper()
	v, e := rv.Compute(context.Background(), r, rv.Options{CadenceNS: 1, Window: w})
	if e != nil {
		t.Fatal(e)
	}
	return v
}

// rat captures the exact binary64 value as a rational, without shared scratch.
func rat(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }

// midpoint returns the exact square of the midpoint of adjacent float candidates.
func midpoint(x, y float64) *big.Rat {
	m := new(big.Rat).Add(rat(x), rat(y))
	m.Quo(m, big.NewRat(2, 1))
	return m.Mul(m, m)
}

// oracle independently reconstructs each window in O(nW) rational operations.
// It checks root rounding cells using Nextafter, not the production root search.
func oracle(t *testing.T, rows []rv.Observation, w int, p []rv.Point) {
	t.Helper()
	mustEqualInt(t, len(p), len(rows), "oracle output shape")
	for i, g := range p {
		count := 0
		for j := i; j >= 0 && count < w && rows[j].Valid; j-- {
			count++
			if rows[j].Reset {
				break
			}
		}
		want := rv.Point{EndNS: rows[i].EndNS, Count: count, Status: rv.Warmup}
		if count == 0 {
			want.Status = rv.Gap
		}
		if count == w {
			want.Status = rv.Ready
			a, c := new(big.Rat), new(big.Rat)
			for j := i - w + 1; j <= i; j++ {
				x := rat(rows[j].LogReturn)
				a.Add(a, new(big.Rat).Mul(x, x))
				if j > i-w+1 {
					z := new(big.Rat).Mul(x, rat(rows[j-1].LogReturn))
					c.Add(c, z.Abs(z))
				}
			}
			c.Mul(c, rat(0x1.921fb54442d18p+0))
			d := new(big.Rat).Sub(a, c)
			want.Variance, _ = a.Float64()
			want.Bipower, _ = c.Float64()
			if d.Sign() > 0 {
				want.PositiveExcess, _ = d.Float64()
			}
			x := g.Volatility
			if x < 0 || math.IsNaN(x) || math.IsInf(x, 0) {
				t.Fatalf("invalid root %g", x)
			}
			odd := math.Float64bits(x)&1 != 0
			if x > 0 {
				cmp := a.Cmp(midpoint(math.Nextafter(x, 0), x))
				if cmp < 0 || cmp == 0 && odd {
					t.Fatalf("root below cell row %d", i)
				}
			}
			cmp := a.Cmp(midpoint(x, math.Nextafter(x, math.Inf(1))))
			if cmp > 0 || cmp == 0 && odd {
				t.Fatalf("root above cell row %d", i)
			}
			want.Volatility = x
		}
		if g != want || math.Float64bits(g.Variance) != math.Float64bits(want.Variance) || math.Float64bits(g.Bipower) != math.Float64bits(want.Bipower) || math.Float64bits(g.PositiveExcess) != math.Float64bits(want.PositiveExcess) {
			t.Fatalf("row %d got %+v want %+v", i, g, want)
		}
		for _, x := range []float64{g.Variance, g.Volatility, g.Bipower, g.PositiveExcess} {
			if math.Signbit(x) {
				t.Fatalf("negative field at %d", i)
			}
		}
	}
}

// mustErrorIs classifies only through errors.Is, never diagnostic text.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v want class %v", err, target)
	}
}

// isNilLike recognizes the package's structural nilability without reflection.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if nilable, ok := value.(interface{ IsNil() bool }); ok {
		return nilable.IsNil()
	}
	return false
}

// mustNilState checks both plain nil and typed-nil public result artifacts.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool compares explicit mask or nilability flags.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t want %t", op, got, want)
	}
}

// mustEqualInt compares exact indices, counts and shapes.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d want %d", op, got, want)
	}
}

// mustEqualString verifies a diagnostic only after sentinel classification.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q want %q", op, got, want)
	}
}

// squaredPowerFixture realizes sum(2^k, low<=k<=high) as exact binary64
// squares. A zero follows each nonzero return, eliminating every adjacent product.
func squaredPowerFixture(low, high int) []float64 {
	var values []float64
	for k := low; k <= high; k++ {
		value := math.Ldexp(1, k/2)
		values = append(values, value, 0)
		if k%2 != 0 {
			values = append(values, value, 0)
		}
	}
	return values
}

// countedContext cancels at a deterministic logical checkpoint rather than a timer.
// It is confined to one Compute caller.
type countedContext struct {
	context.Context
	calls, stop int
	cancel      context.CancelFunc
}

// Err counts checks and exposes a standard context cancellation cause.
func (c *countedContext) Err() error {
	c.calls++
	if c.calls >= c.stop {
		c.cancel()
	}
	return c.Context.Err()
}
