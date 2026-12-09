// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino_test centralizes procedural fixtures, contract assertions and independent oracles.
// All tests use the public sortino surface; no reflection or internal test exports are needed.
package sortino_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/sortino"
)

// mustErrorIs checks sentinel classification, including nil success.
// Error message text is deliberately not part of the assertion.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want errors.Is(%v)", err, target)
	}
}

// isNilLike recognizes ordinary nil and the structural core.Nilable method set.
// An arbitrary non-nil value without that method is not treated as nil.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if v, ok := value.(interface{ IsNil() bool }); ok {
		return v.IsNil()
	}
	return false
}

// mustNilState anchors pointer presence separately from analytical validity.
// A typed-nil Result inside an interface must still be recognized.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool asserts an exact status flag with operation-specific diagnostics.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt asserts exact counts and other integer metadata.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString compares stable reason codes rather than error text.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// mustBits compares represented binary64 values, including the sign of zero.
// No tolerance is allowed because the numerical contract is nearest-even.
func mustBits(t *testing.T, got, want float64, op string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %.17g (%016x), want %.17g (%016x)", op, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// mustResult checks every field of a successful detached artifact.
// Pointer presence is checked first so a broken nil result fails with a useful diagnostic.
func mustResult(t *testing.T, got *sortino.Result, want sortino.Result) {
	t.Helper()
	mustNilState(t, got, false, "result")
	mustBits(t, got.Value, want.Value, "Value")
	mustBits(t, got.Annualized, want.Annualized, "Annualized")
	mustEqualBool(t, got.Valid, want.Valid, "Valid")
	mustEqualBool(t, got.AnnualizedValid, want.AnnualizedValid, "AnnualizedValid")
	mustEqualString(t, got.Reason, want.Reason, "Reason")
	mustEqualInt(t, got.Count, want.Count, "Count")
}

// evaluate invokes the canonical facade with an explicit scaling policy.
// The caller expects success and receives the whole independently owned artifact.
func evaluate(t *testing.T, returns, target []float64, k float64) *sortino.Result {
	t.Helper()
	got, err := sortino.Compute(context.Background(), returns, target, sortino.Options{PeriodsPerYear: k})
	if err != nil {
		t.Fatal(err)
	}
	mustNilState(t, got, false, "Compute")
	return got
}

// excess supplies an explicit zero target for fixtures that already represent excess.
// This helper must not be used to justify pre-subtraction of arbitrary production operands.
func excess(t *testing.T, values []float64, k float64) *sortino.Result {
	t.Helper()
	return evaluate(t, values, make([]float64, len(values)), k)
}

// fixture creates deterministic unequal MAR and mixed-sign returns on an exact dyadic grid.
// Time and Space O(n); callers prepare it outside benchmark timing.
func fixture(n int) (returns, target []float64) {
	returns, target = make([]float64, n), make([]float64, n)
	for i := range returns {
		// Deterministic unequal MAR and asymmetric return regimes.
		returns[i] = float64((i%31)-8) / 1024
		target[i] = float64(i%7) / 4096
	}
	return returns, target
}

// pollContext delegates real cancellation semantics to a standard context,
// but triggers cancellation at an exact Err poll rather than by wall time.
// It is intentionally used by one caller only.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, polls int
}

// Err advances a single-caller logical poll counter and triggers real cancellation.
// The embedded standard context supplies the actual error identity.
func (c *pollContext) Err() error {
	c.polls++
	if c.polls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// oracleRoot evaluates sqrt(square) in 8192-bit precision. An exact rational
// midpoint check certifies the resulting binary64 candidate independently of
// the approximation. For the tested finite inputs there is no tolerance: bits
// must match, including ties, subnormal values and positive zero.
func oracleRoot(t *testing.T, square *big.Rat, negative bool) (float64, error) {
	t.Helper()
	limit := new(big.Rat).SetFloat64(math.MaxFloat64)
	limit.Mul(limit, limit)
	if square.Cmp(limit) > 0 {
		return 0, sortino.ErrOverflow
	}
	const oraclePrecision = 8192 // Exceeds the exponent spread of these small exact rational fixtures.
	root := new(big.Float).SetPrec(oraclePrecision).SetMode(big.ToNearestEven).SetRat(square)
	root.Sqrt(root)
	candidate, _ := root.Float64()
	// Certify correct rounding: the exact squared input must lie between the
	// squared midpoints surrounding the candidate, with ties belonging to even.
	for _, direction := range []float64{math.Inf(-1), math.Inf(1)} {
		neighbor := math.Nextafter(candidate, direction)
		if neighbor < 0 || math.IsInf(neighbor, 0) {
			continue
		}
		mid := new(big.Rat).SetFloat64(candidate)
		mid.Add(mid, new(big.Rat).SetFloat64(neighbor))
		mid.Quo(mid, big.NewRat(2, 1))
		mid.Mul(mid, mid)
		cmp := square.Cmp(mid)
		if (neighbor < candidate && cmp < 0) || (neighbor > candidate && cmp > 0) || (cmp == 0 && math.Float64bits(candidate)&1 != 0) {
			t.Fatalf("oracle candidate %.17g is outside its exact rounding interval", candidate)
		}
	}
	if negative && candidate != 0 {
		candidate = -candidate
	}
	return candidate, nil
}

// rationalOracle evaluates mean and full-count downside separately using exact rationals.
// Inputs are finite aligned pairs with valid K; errors are limited to exact output range.
// Time O(n) rational operations, plus fixed high-precision root certification.
func rationalOracle(t *testing.T, returns, target []float64, k float64) (sortino.Result, error) {
	t.Helper()
	n := len(returns)
	result := sortino.Result{Count: n}
	if n == 0 {
		result.Reason = sortino.ReasonInsufficient
		return result, nil
	}
	var sum, lower big.Rat
	for i, value := range returns {
		e := new(big.Rat).Sub(new(big.Rat).SetFloat64(value), new(big.Rat).SetFloat64(target[i]))
		sum.Add(&sum, e)
		if e.Sign() < 0 {
			lower.Add(&lower, new(big.Rat).Mul(e, e))
		}
	}
	if lower.Sign() == 0 {
		result.Reason = sortino.ReasonZeroDownside
		return result, nil
	}
	// Evaluate the original mean and downside-mean separately, rather than
	// copying the production integer normalization and rounding derivation.
	count := big.NewRat(int64(n), 1)
	mean := new(big.Rat).Quo(&sum, count)
	downsideMean := new(big.Rat).Quo(&lower, count)
	square := new(big.Rat).Mul(mean, mean)
	square.Quo(square, downsideMean)
	value, err := oracleRoot(t, square, mean.Sign() < 0)
	if err != nil {
		return sortino.Result{}, err
	}
	result.Value, result.Valid = value, true
	if k > 0 {
		square.Mul(square, new(big.Rat).SetFloat64(k))
		annual, err := oracleRoot(t, square, mean.Sign() < 0)
		if err != nil {
			return sortino.Result{}, err
		}
		result.Annualized, result.AnnualizedValid = annual, true
	}
	return result, nil
}

// checkOracle compares the canonical facade with an independent exact reference.
// Both output bits and atomic failure classification are checked.
func checkOracle(t *testing.T, returns, target []float64, k float64) {
	t.Helper()
	want, wantErr := rationalOracle(t, returns, target, k)
	got, err := sortino.Compute(context.Background(), returns, target, sortino.Options{PeriodsPerYear: k})
	mustErrorIs(t, err, wantErr)
	if wantErr != nil {
		mustNilState(t, got, true, "oracle error")
		return
	}
	mustResult(t, got, want)
}

// finiteFromBits maps only non-finite encodings into the finite range.
func finiteFromBits(bits uint64) float64 {
	if bits&(uint64(0x7ff)<<52) == uint64(0x7ff)<<52 {
		bits &^= uint64(1) << 52
	}
	return math.Float64frombits(bits)
}

// benchmarkCompute validates the intended workload before resetting the timer.
// Each iteration measures one complete public batch call and checks its error.
func benchmarkCompute(b *testing.B, r, target []float64, k float64) {
	b.Helper()
	ctx := context.Background()
	opts := sortino.Options{PeriodsPerYear: k}
	got, err := sortino.Compute(ctx, r, target, opts)
	if err != nil || got == nil || !got.Valid || !got.AnnualizedValid {
		b.Fatalf("invalid benchmark admission: %v %v", got, err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err = sortino.Compute(ctx, r, target, opts); err != nil {
			b.Fatal(err)
		}
	}
}

// mustInputBits verifies ownership on success and on failure, including signed zero and NaN.
// Unlike numerical slice equality it cannot conceal bit changes in exceptional fixtures.
func mustInputBits(t *testing.T, got, want []float64, op string) {
	t.Helper()
	mustEqualBool(t, got == nil, want == nil, op+" nilness")
	mustEqualInt(t, len(got), len(want), op+" length")
	for i := range got {
		if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
			t.Fatalf("%s[%d]: input bits changed from %016x to %016x", op, i, math.Float64bits(want[i]), math.Float64bits(got[i]))
		}
	}
}

// mustFacadeOutcome checks the complete result or error identities against the canonical call.
// All six sentinels and both standard context errors are checked, including false classifications.
func mustFacadeOutcome(t *testing.T, got *sortino.Result, err error, canonical *sortino.Result, canonicalErr error) {
	t.Helper()
	if canonicalErr == nil {
		if err != nil {
			t.Fatalf("wrapper unexpectedly failed: %v", err)
		}
		mustNilState(t, canonical, false, "canonical result")
		mustResult(t, got, *canonical)
		return
	}
	mustNilState(t, canonical, true, "canonical atomicity")
	mustNilState(t, got, true, "wrapper atomicity")
	if err == nil {
		t.Fatalf("wrapper accepted canonical failure: %v", canonicalErr)
	}
	for _, sentinel := range []error{sortino.ErrNilContext, sortino.ErrInvalidOption, sortino.ErrNilInput,
		sortino.ErrShape, sortino.ErrNonFinite, sortino.ErrOverflow, context.Canceled, context.DeadlineExceeded} {
		mustEqualBool(t, errors.Is(err, sentinel), errors.Is(canonicalErr, sentinel), "wrapper error identity: "+sentinel.Error())
	}
}
