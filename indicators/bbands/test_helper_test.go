// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands_test centralizes fixtures, assertions and independent numerical oracles.
// Tests use explicit masks, binary64 bit comparisons and independent arithmetic.
package bbands_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/indicators/bbands"
)

// mustErrorIs classifies errors by sentinel identity, including wrapped diagnostics.
// It also supports nil as an expected successful outcome.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v; want errors.Is(%v)", err, target)
	}
}

// mustNilState asserts nilability using the same structural method contract as core.Nilable.
func mustNilState(t *testing.T, value any, want bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), want, op)
}

// isNilLike recognizes typed nil values without reflection.
// A non-nil value without IsNil is not assumed to represent nil.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if v, ok := value.(interface{ IsNil() bool }); ok {
		return v.IsNil()
	}
	return false
}

// mustEqualBool compares exact readiness flags and boolean contract predicates.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t want %t", op, got, want)
	}
}

// mustEqualInt compares exact lengths, indices and observation counts.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d want %d", op, got, want)
	}
}

// compute calls the canonical facade and verifies the complete successful shape.
// Tests use it only when failure is not part of the expected scenario.
func compute(t *testing.T, x []float64, opts bbands.Options) *bbands.Result {
	t.Helper()
	r, err := bbands.Compute(context.Background(), x, opts)
	if err != nil {
		t.Fatal(err)
	}
	mustNilState(t, r, false, "success")
	assertShape(t, r, len(x))
	return r
}

// channels returns numerical slices in the fixed order used by row assertions.
// It borrows their backing storage; it is not a detached result copy.
func channels(r *bbands.Result) [][]float64 {
	return [][]float64{r.Middle, r.Upper, r.Lower, r.PercentB, r.Bandwidth}
}

// masks returns the three independent readiness slices in assertion order.
func masks(r *bbands.Result) [][]bool { return [][]bool{r.Valid, r.PercentBValid, r.BandwidthValid} }

// assertShape checks non-nil slices and exact alignment, including an empty result.
func assertShape(t *testing.T, r *bbands.Result, n int) {
	t.Helper()
	for _, c := range channels(r) {
		if c == nil {
			t.Fatal("nil numeric slice")
		}
		mustEqualInt(t, len(c), n, "channel length")
	}
	for _, m := range masks(r) {
		if m == nil {
			t.Fatal("nil mask slice")
		}
		mustEqualInt(t, len(m), n, "mask length")
	}
}

// assertBits compares binary64 encodings, preserving exact zero signs and ties.
func assertBits(t *testing.T, got, want float64, op string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %.17g (%016x) want %.17g (%016x)", op, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// orderedBits maps IEEE sign/magnitude to monotone integer order.
func orderedBits(v float64) uint64 {
	b := math.Float64bits(v)
	if b>>63 != 0 {
		return ^b
	}
	return b | (1 << 63)
}

// assertULP compares finite values by monotone binary64 encodings.
// The acceptance bound is fixed before comparing any approximate golden value.
// The independent high-precision oracle below normally requires bit equality.
func assertULP(t *testing.T, got, want float64, limit uint64, op string) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) {
		t.Fatalf("%s nonfinite: %g", op, got)
	}
	a, b := orderedBits(got), orderedBits(want)
	if a < b {
		a, b = b, a
	}
	if a-b > limit {
		t.Fatalf("%s: got %.17g want %.17g (%d ULP > %d)", op, got, want, a-b, limit)
	}
}

// assertRow checks all five channels against the three distinct mask domains.
// Undefined payloads and exact zero are always compared bitwise.
func assertRow(t *testing.T, r *bbands.Result, i int, values [5]float64, valid [3]bool, ulp uint64) {
	t.Helper()
	for j, m := range masks(r) {
		mustEqualBool(t, m[i], valid[j], "mask")
	}
	for j, c := range channels(r) {
		mask := 0
		if j >= 3 {
			mask = j - 2
		}
		if !valid[mask] || values[j] == 0 || ulp == 0 {
			assertBits(t, c[i], values[j], "channel")
		} else {
			assertULP(t, c[i], values[j], ulp, "channel")
		}
	}
}

// assertSame compares the complete aligned prefix without reflection or an offset tolerance.
func assertSame(t *testing.T, a, b *bbands.Result, n int) {
	t.Helper()
	for j, c := range channels(a) {
		for i := 0; i < n; i++ {
			assertBits(t, c[i], channels(b)[j][i], "detached/prefix channel")
		}
	}
	for j, m := range masks(a) {
		for i := 0; i < n; i++ {
			mustEqualBool(t, m[i], masks(b)[j][i], "detached/prefix mask")
		}
	}
}

// quotes generates a reproducible binary-tick price path with varying range.
// No setup is included in benchmark timing.
func quotes(n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = 100 + float64((i*37)%257)/64 + float64((i/97)%11)/16
	}
	return x
}

// cancelOnPoll wraps a real cancelable context with deterministic cancellation.
// It is used by a single Compute invocation, never shared among goroutines.
type cancelOnPoll struct {
	context.Context
	cancel    context.CancelFunc
	calls, at int // Observed poll count and trigger (zero disables injection).
}

// Err polls the underlying context and injects cancellation on the selected call.
// This deterministic test context is not safe for concurrent use.
func (c *cancelOnPoll) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// pollContext creates a real cancelable context with an optional deterministic polling trigger.
// The caller must release the returned cancellation function even after a successful probe.
func pollContext(at int) (*cancelOnPoll, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	return &cancelOnPoll{Context: ctx, cancel: cancel, at: at}, cancel
}

// 8192 bits cover the binary64 exponent span and adversarial cancellation in
// these bounded fixtures. This is an independent high-precision test oracle,
// not a universal proof that all algebraic midpoints are resolved at 8192 bits.
const oraclePrecision = 8192

// oracleFloat allocates an independent high-precision nearest-even reference operand.
func oracleFloat() *big.Float { return new(big.Float).SetPrec(oraclePrecision) }

// oracleWindow recomputes mean and variance directly from exact rational observations.
// Rational roots use exact channel formulas; irrational roots use the fixed precision.
// Returns the five values, three masks and a strict output-range violation flag.
func oracleWindow(x []float64, o bbands.Options) ([5]float64, [3]bool, bool) {
	var out [5]float64
	valid := [3]bool{true, false, false}
	var sum, mean, m2, v, d, q, k big.Rat
	// Direct rational mean is independent of the production dyadic grid.
	for _, value := range x {
		sum.Add(&sum, v.SetFloat64(value))
	}
	mean.Quo(&sum, q.SetInt64(int64(len(x))))
	// Center each original sample exactly before squaring.
	for _, value := range x {
		d.Sub(v.SetFloat64(value), &mean)
		m2.Add(&m2, q.Mul(&d, &d))
	}
	m2.Quo(&m2, q.SetInt64(int64(len(x)-o.DDOF)))
	// A rational square root permits fully exact output comparisons, including zero and ties.
	// An irrational root instead uses the independently chosen high precision below.
	if std, exact := oracleRationalRoot(&m2); exact {
		d.Sub(v.SetFloat64(x[len(x)-1]), &mean)
		return oracleRationalChannels(&mean, &d, std, o.Multiplier)
	}
	center := oracleFloat().SetRat(&mean)
	std := oracleFloat().Sqrt(oracleFloat().SetRat(&m2))
	halfWidth := oracleFloat().Mul(std, oracleFloat().SetRat(k.SetFloat64(o.Multiplier)))
	width := oracleFloat().Mul(halfWidth, oracleFloat().SetInt64(2))
	values := [5]*big.Float{center, oracleFloat().Add(center, halfWidth), oracleFloat().Sub(center, halfWidth), oracleFloat(), oracleFloat()}
	if m2.Sign() > 0 {
		valid[1] = true
		d.Sub(v.SetFloat64(x[len(x)-1]), &mean)
		values[3].Quo(oracleFloat().SetRat(&d), width).Add(values[3], oracleFloat().SetFloat64(0.5))
	}
	if mean.Sign() > 0 {
		valid[2] = true
		values[4].Quo(width, center)
	}
	maxN := oracleFloat().SetFloat64(math.MaxFloat64)
	for i, f := range values {
		if oracleFloat().Abs(f).Cmp(maxN) > 0 {
			return out, valid, true
		}
		out[i], _ = f.Float64()
		if f.Sign() == 0 {
			out[i] = 0
		}
	}
	return out, valid, false
}

// assertOracle compares the full public result against independent per-window reference values.
// A later overflowing window requires a nil result, even if all previous rows were representable.
func assertOracle(t *testing.T, x []float64, o bbands.Options) {
	t.Helper()
	r, err := bbands.Compute(context.Background(), x, o)
	wantOverflow := false
	for i := o.Period - 1; i < len(x); i++ {
		values, valid, overflow := oracleWindow(x[i-o.Period+1:i+1], o)
		if overflow {
			wantOverflow = true
			break
		}
		if err == nil {
			// Well-conditioned oracle outputs must agree to 32 ULP; this suite
			// deliberately enforces bit equality for these particular fixtures.
			assertRow(t, r, i, values, valid, 0)
		}
	}
	if wantOverflow {
		mustErrorIs(t, err, bbands.ErrOverflow)
		mustNilState(t, r, true, "oracle overflow")
		return
	}
	if err != nil {
		t.Fatalf("unexpected error: %v (opts=%+v x=%v)", err, o, x)
	}
	assertShape(t, r, len(x))
	for i := 0; i < min(len(x), o.Period-1); i++ {
		assertRow(t, r, i, [5]float64{}, [3]bool{}, 0)
	}
}

// facadeCase binds a public convenience call to its independently specified canonical options.
// It never duplicates the production option assembly or calls a private function.
type facadeCase struct {
	name string
	opts bbands.Options
	call func(context.Context, []float64) (*bbands.Result, error)
}

// facades returns the complete convenience API matrix for a requested period and multiplier.
// Classic deliberately ignores those caller-supplied values because its preset is explicit.
func facades(period int, multiplier float64) []facadeCase {
	return []facadeCase{
		{"population", bbands.Options{Period: period, DDOF: 0, Multiplier: multiplier}, func(ctx context.Context, x []float64) (*bbands.Result, error) {
			return bbands.ComputePopulation(ctx, x, period, multiplier)
		}},
		{"sample", bbands.Options{Period: period, DDOF: 1, Multiplier: multiplier}, func(ctx context.Context, x []float64) (*bbands.Result, error) {
			return bbands.ComputeSample(ctx, x, period, multiplier)
		}},
		{"classic", bbands.Options{Period: 20, DDOF: 0, Multiplier: 2}, bbands.ComputeClassic},
	}
}

// assertFacadeParity compares all eight channels bitwise, or the stable sentinel category on failure.
// It also verifies complete shape and atomicity rather than treating nil results as empty results.
func assertFacadeParity(t *testing.T, f facadeCase, x []float64) {
	t.Helper()
	ctx := context.Background()
	want, wantErr := bbands.Compute(ctx, x, f.opts)
	got, gotErr := f.call(ctx, x)
	if wantErr == nil {
		mustErrorIs(t, gotErr, nil)
		mustNilState(t, got, false, "wrapper success")
		assertShape(t, got, len(x))
		assertSame(t, got, want, len(x))
		return
	}
	mustNilState(t, got, true, "wrapper failure")
	for _, category := range []error{bbands.ErrNilContext, bbands.ErrInvalidOption, bbands.ErrNonFinite, bbands.ErrOverflow, context.Canceled, context.DeadlineExceeded} {
		if errors.Is(wantErr, category) {
			mustErrorIs(t, gotErr, category)
			return
		}
	}
	t.Fatalf("unclassified canonical error: %v", wantErr)
}

// oracleRationalRoot recognizes perfect squares of rational variance without approximation.
// A reduced nonnegative fraction has rational square root exactly when both integers are squares.
// This test helper uses direct rational variance, never the production lattice numerators.
func oracleRationalRoot(variance *big.Rat) (*big.Rat, bool) {
	var num, den, square big.Int
	num.Sqrt(variance.Num())
	den.Sqrt(variance.Denom())
	if square.Mul(&num, &num).Cmp(variance.Num()) != 0 || square.Mul(&den, &den).Cmp(variance.Denom()) != 0 {
		return nil, false
	}
	return new(big.Rat).SetFrac(&num, &den), true
}

// oracleRationalChannels evaluates all five formulas exactly when sigma is rational.
// It uses strict exact range comparisons and Rat.Float64 nearest-even conversion, avoiding
// spurious signed underflow when a mathematically zero expression involves non-dyadic rationals.
func oracleRationalChannels(mean, deviation, std *big.Rat, multiplier float64) ([5]float64, [3]bool, bool) {
	var out [5]float64
	valid := [3]bool{true, std.Sign() > 0, mean.Sign() > 0}
	var values [5]big.Rat
	var k, h, width, half, two, maxN, magnitude big.Rat
	h.Mul(std, k.SetFloat64(multiplier))
	width.Mul(&h, two.SetInt64(2))
	values[0].Set(mean)
	values[1].Add(mean, &h)
	values[2].Sub(mean, &h)
	if valid[1] {
		values[3].Quo(deviation, &width).Add(&values[3], half.SetFrac64(1, 2))
	}
	if valid[2] {
		values[4].Quo(&width, mean)
	}
	maxN.SetFloat64(math.MaxFloat64)
	for i := range values {
		if magnitude.Abs(&values[i]).Cmp(&maxN) > 0 {
			return out, valid, true
		}
		out[i], _ = values[i].Float64()
	}
	return out, valid, false
}
