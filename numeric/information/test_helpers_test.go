// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information_test verifies the public histogram comparison boundary.
// Helpers use rational normalization and independent high-precision entropy,
// never the production cross-product ratio or its Taylor branch.
package information_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/numeric/information"
)

const (
	oraclePrecision     = 256   // Binary precision for every oracle operation.
	oracleTerms         = 100   // Atanh terms on [1,2]; |z| <= 1/3.
	relativeTolerance   = 2e-12 // Required even for tiny nonzero divergence.
	coarseningTolerance = 1e-13 // Absolute allowance for common coarsening.
)

// bf allocates a fresh 256-bit receiver; no arithmetic state is shared.
func bf() *big.Float { return new(big.Float).SetPrec(oraclePrecision) }

// integer represents a small exact integer at oracle precision.
func integer(x int64) *big.Float { return bf().SetInt64(x) }

// logUnit evaluates ln(x) for 1 <= x <= 2 via 2*atanh((x-1)/(x+1)).
// The 100-term tail is < 2^-310; all operations are rounded at 256 bits.
// Time O(oracleTerms) fixed-precision operations; independent of the JS series.
func logUnit(x *big.Float) *big.Float {
	// Reduce to |z| <= 1/3, avoiding slow convergence near zero or infinity.
	z := bf().Quo(bf().Sub(x, integer(1)), bf().Add(x, integer(1)))
	z2 := bf().Mul(z, z)
	power := bf().Set(z)
	sum := bf()
	for k := int64(0); k < oracleTerms; k++ {
		sum.Add(sum, bf().Quo(power, integer(2*k+1))) // Ascending odd powers.
		power.Mul(power, z2)
	}
	return sum.Mul(sum, integer(2))
}

// logRat converts a positive exact rational at 256 bits and range-reduces it.
// The identity ln(x)=ln(m)+e*ln(2) with m in [1,2) handles rare masses.
func logRat(r *big.Rat) *big.Float {
	x := bf().SetRat(r)
	mant := bf()
	exp := x.MantExp(mant) // MantExp yields [1/2,1); move to [1,2).
	mant.Mul(mant, integer(2))
	exp--
	return bf().Add(logUnit(mant), bf().Mul(integer(int64(exp)), logUnit(integer(2))))
}

// entropy returns -r*ln(r) at high precision, with exact zero at absent mass.
func entropy(r *big.Rat) *big.Float {
	if r.Sign() == 0 {
		return bf() // Never evaluate ln(0).
	}
	return bf().Neg(bf().Mul(bf().SetRat(r), logRat(r)))
}

// share constructs an exact rational from admitted counts without float conversion.
func share(a, A uint64) *big.Rat {
	return new(big.Rat).SetFrac(new(big.Int).SetUint64(a), new(big.Int).SetUint64(A))
}

// oracle computes a single bin via the high-precision entropy identity.
// Exact rational equality is tested separately, so exact zeros remain exact.
// No production ratio, branch threshold, summation order or float64 log is reused.
func oracle(a, b, A, B uint64) *big.Float {
	p, q := share(a, A), share(b, B)
	if p.Cmp(q) == 0 {
		return bf()
	}
	m := new(big.Rat).Quo(new(big.Rat).Add(p, q), big.NewRat(2, 1))
	return bf().Sub(entropy(m), bf().Quo(bf().Add(entropy(p), entropy(q)), integer(2)))
}

// exactTotal is an independent arbitrary-integer total for admitted test fixtures.
// It intentionally does not use production's subtraction-guard accumulator.
func exactTotal(t *testing.T, counts []uint64) uint64 {
	t.Helper()
	total := new(big.Int)
	for _, count := range counts {
		total.Add(total, new(big.Int).SetUint64(count))
	}
	if !total.IsUint64() || total.Sign() <= 0 || total.Uint64() > information.MaxTotal {
		t.Fatalf("invalid oracle fixture total: %s", total)
	}
	return total.Uint64()
}

// mustErrorIs checks error identity instead of parsing human diagnostics.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want class=%v", err, target)
	}
}

// isNilLike handles only this suite's explicit structural nilability domain.
// Unknown typed-nil pointer types are not classified with reflection.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if nilable, ok := value.(interface{ IsNil() bool }); ok {
		return nilable.IsNil()
	}
	return false
}

// mustNilState validates nil and typed-nil artifacts through their contract.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool reports a structural flag mismatch.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t want %t", op, got, want)
	}
}

// mustEqualInt reports an exact index or shape mismatch.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d want %d", op, got, want)
	}
}

// mustEqualString compares optional human diagnostics, never error classes.
func mustEqualString(t *testing.T, got, want string, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q want %q", op, got, want)
	}
}

// solve invokes the canonical public operation with an explicit fixture budget.
// It checks the structural result independently before numerical assertions.
func solve(t *testing.T, a, b []uint64) *information.JSResult {
	t.Helper()
	r, err := information.JensenShannon(context.Background(), a, b, len(a))
	if err != nil || r.IsNil() {
		t.Fatalf("result=%v error=%v", r, err)
	}
	mustEqualInt(t, len(r.Contributions), len(a), "trace length")
	if r.LeftTotal != exactTotal(t, a) || r.RightTotal != exactTotal(t, b) {
		t.Fatal("incorrect exact totals")
	}
	return r
}

// closeValue applies a relative tolerance at all positive scales and exact
// positive zero otherwise. No absolute floor can hide the unit-product signal.
func closeValue(t *testing.T, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || (want == 0 && math.Float64bits(got) != 0) ||
		(want != 0 && math.Abs(got-want) > relativeTolerance*math.Abs(want)) {
		t.Fatalf("got %.17g want %.17g", got, want)
	}
}

// checkOracle compares all bins, the first computed maximum and the total.
// The oracle total is accumulated at high precision before conversion to float64.
func checkOracle(t *testing.T, a, b []uint64) {
	t.Helper()
	r := solve(t, a, b)
	A, B := exactTotal(t, a), exactTotal(t, b)
	sum := bf()
	first := 0
	for i := range a {
		v := oracle(a[i], b[i], A, B)
		want, _ := v.Float64()
		got, ok := r.Contribution(i)
		mustEqualBool(t, ok, true, "existing oracle bin")
		closeValue(t, got, want)
		if got > r.Contributions[first] {
			first = i
		}
		sum.Add(sum, v)
	}
	want, _ := sum.Float64()
	closeValue(t, r.Nats, want)
	mustEqualInt(t, r.MaxIndex, first, "first maximum")
}

// pollContext deterministically cancels at the specified logical Err observation.
// It wraps a real cancelable context, so Done and Err remain consistent after
// cancellation. Tests never rely on timers or scheduling of a worker goroutine.
type pollContext struct {
	context.Context
	remaining int
	cancel    context.CancelFunc
}

// Err advances the test's logical poll counter before reporting context state.
func (c *pollContext) Err() error {
	c.remaining--
	if c.remaining <= 0 {
		c.cancel()
	}
	return c.Context.Err()
}

// checkWideAdmission uses arbitrary-width integer sums to classify full-width inputs.
// Exact rational share equality is independent of production wide-limb arithmetic.
// It validates atomic errors, exact totals, nonnegative finite contributions, symmetry,
// and the first computed maximum. Time O(k) bounded-width operations for fuzz inputs.
func checkWideAdmission(t *testing.T, a, b []uint64, budget int) {
	t.Helper()
	accumulate := func(counts []uint64) *big.Int {
		total := new(big.Int)
		for _, count := range counts {
			total.Add(total, new(big.Int).SetUint64(count))
		}
		return total
	}
	A, B := accumulate(a), accumulate(b)
	limit := new(big.Int).SetUint64(information.MaxTotal)
	var expected error
	switch {
	case len(a) == 0 || len(a) != len(b):
		expected = information.ErrShape
	case budget <= 0 || len(a) > budget:
		expected = information.ErrBudget
	case A.Cmp(limit) > 0 || B.Cmp(limit) > 0:
		expected = information.ErrExactRange
	case A.Sign() == 0 || B.Sign() == 0:
		expected = information.ErrEmptyMass
	}
	ctx := context.Background()
	r, err := information.JensenShannon(ctx, a, b, budget)
	if expected != nil {
		mustErrorIs(t, err, expected)
		mustNilState(t, r, true, "wide admission failure")
		return
	}
	if err != nil || r.IsNil() {
		t.Fatalf("wide admission rejected: %v", err)
	}
	if r.LeftTotal != A.Uint64() || r.RightTotal != B.Uint64() || len(r.Contributions) != len(a) || math.IsNaN(r.Nats) || math.IsInf(r.Nats, 0) || r.Nats < 0 || r.Nats > math.Ln2+64*0x1p-52 {
		t.Fatal("invalid wide result")
	}
	swapped := solve(t, b, a)
	if math.Float64bits(r.Nats) != math.Float64bits(swapped.Nats) || r.MaxIndex != swapped.MaxIndex {
		t.Fatal("wide symmetry failed")
	}
	first := 0
	for i, got := range r.Contributions {
		if math.IsNaN(got) || math.IsInf(got, 0) || got < 0 || math.Float64bits(got) != math.Float64bits(swapped.Contributions[i]) {
			t.Fatalf("wide contribution %d: %g", i, got)
		}
		equal := share(a[i], A.Uint64()).Cmp(share(b[i], B.Uint64())) == 0
		if equal && math.Float64bits(got) != 0 || !equal && got <= 0 {
			t.Fatalf("exact equality mismatch at %d: equal=%t value=%g", i, equal, got)
		}
		if got > r.Contributions[first] {
			first = i
		}
	}
	mustEqualInt(t, r.MaxIndex, first, "wide first maximum")
}
