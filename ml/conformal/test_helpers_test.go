// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal_test checks public contracts using independent exact arithmetic.
// The reference scans candidate scores without invoking the production ordering algorithm.
package conformal_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/ml/conformal"
)

// mustErrorIs checks sentinel identity rather than using error strings as a protocol.
func mustErrorIs(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error=%v, want class %v", got, want)
	}
}

// isNilLike implements the structural nilability convention for this test domain.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if n, ok := value.(interface{ IsNil() bool }); ok {
		return n.IsNil()
	}
	return false
}

// mustNilState verifies the pointer-state contract independently of result validity.
func mustNilState(t *testing.T, value any, want bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), want, op)
}

// mustEqualBool asserts an exact boolean, including availability masks.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt asserts exact discrete counts and ranks, without a tolerance.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString checks diagnostic formatting only after independent error classification.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// mustFloat compares the binary64 representation, including the sign of zero.
func mustFloat(t *testing.T, got, want float64, op string) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: got %g (%016x), want %g (%016x)", op, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// mustBounds compares endpoints individually to detect signed-zero or one-ULP regressions.
func mustBounds(t *testing.T, got, want conformal.Bounds) {
	t.Helper()
	mustFloat(t, got.Lower, want.Lower, "lower")
	mustFloat(t, got.Upper, want.Upper, "upper")
}

// point constructs the public degenerate interval representation without arithmetic.
func point(p float64) conformal.Bounds { return conformal.Bounds{Lower: p, Upper: p} }

// points makes a detached calibration fixture from a fixed scalar baseline.
func points(p float64, ys ...float64) []conformal.Example {
	out := make([]conformal.Example, len(ys))
	for i, y := range ys {
		out[i] = conformal.Example{Base: point(p), Target: y}
	}
	return out
}

// plan creates an explicit resource policy; examples and tests never depend on defaults.
func plan(num, den uint32, limit int) conformal.Plan {
	return conformal.Plan{Alpha: conformal.Fraction{Num: num, Den: den}, MaxRows: limit}
}

// mustFit runs the public facade and requires a complete non-nil successful result.
func mustFit(t *testing.T, rows []conformal.Example, p conformal.Plan) *conformal.FitResult {
	t.Helper()
	r, err := conformal.Fit(context.Background(), rows, p)
	if err != nil || r == nil {
		t.Fatalf("Fit: result=%v error=%v", r, err)
	}
	return r
}

// mustApply runs the public facade and requires a complete non-nil successful result.
func mustApply(t *testing.T, m conformal.Calibration, rows []conformal.Bounds) *conformal.IntervalResult {
	t.Helper()
	r, err := conformal.Apply(context.Background(), m, rows)
	if err != nil || r == nil {
		t.Fatalf("Apply: result=%v error=%v", r, err)
	}
	return r
}

// mustFitError checks the no-partial-result rule and optionally the indexed diagnostic.
// Diagnostic text is never used to decide the error class.
func mustFitError(ctx context.Context, t *testing.T, rows []conformal.Example, p conformal.Plan, want error, index int) {
	t.Helper()
	r, err := conformal.Fit(ctx, rows, p)
	mustNilState(t, r, true, "failed Fit")
	mustErrorIs(t, err, want)
	if index >= 0 {
		mustEqualString(t, err.Error(), fmt.Sprintf("row %d: %s", index, want), "row diagnostic")
	}
}

// mustApplyError checks atomic failure, original source index and preserved error identity.
func mustApplyError(ctx context.Context, t *testing.T, m conformal.Calibration, rows []conformal.Bounds, want error, index int) {
	t.Helper()
	r, err := conformal.Apply(ctx, m, rows)
	mustNilState(t, r, true, "failed Apply")
	mustErrorIs(t, err, want)
	if index >= 0 {
		mustEqualString(t, err.Error(), fmt.Sprintf("row %d: %s", index, want), "row diagnostic")
	}
}

// rat converts an already finite binary64 value to its exact rational representation.
func rat(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }

// exactScore computes both rational differences, which cannot overflow, and clamps at zero.
// This reference deliberately differs from the production one-sided floating-point kernel.
func exactScore(row conformal.Example) *big.Rat {
	l := new(big.Rat).Sub(rat(row.Base.Lower), rat(row.Target))
	u := new(big.Rat).Sub(rat(row.Target), rat(row.Base.Upper))
	r := new(big.Rat)
	if l.Cmp(r) > 0 {
		r.Set(l)
	}
	if u.Cmp(r) > 0 {
		r.Set(u)
	}
	return r
}

// exactRank uses the complementary floor identity with arbitrary-precision integers.
// ceil(N*(1-alpha)) = N-floor(N*alpha), independently of the production product.
func exactRank(n int, a conformal.Fraction) int {
	N := big.NewInt(int64(n) + 1)
	product := new(big.Int).Mul(N, new(big.Int).SetUint64(uint64(a.Num)))
	floor := new(big.Int).Quo(product, new(big.Int).SetUint64(uint64(a.Den)))
	return int(new(big.Int).Sub(N, floor).Int64())
}

// rationalCeiling independently rounds an exact nonnegative rational toward positive infinity.
// big.Rat.Float64 supplies nearest rounding; exact comparison detects inward conversion.
func rationalCeiling(x *big.Rat) float64 {
	f, _ := x.Float64()
	if !math.IsInf(f, 1) && rat(f).Cmp(x) < 0 {
		f = math.Nextafter(f, math.Inf(1))
	}
	return f
}

// oracleRadius finds the least rational score whose closed sublevel set contains k rows.
// It scans all candidates instead of sorting, then independently rounds each score upward
// to determine the public Below/Equal counts, including distinct exact scores that coalesce.
// Time O(n^2), Space O(n); keep this reference on bounded test fixtures only.
func oracleRadius(rows []conformal.Example, k int) (radius float64, below, equal int) {
	exact := make([]*big.Rat, len(rows))
	for i, row := range rows {
		exact[i] = exactScore(row)
	}
	var best *big.Rat
	for _, candidate := range exact {
		count := 0
		for _, s := range exact {
			if s.Cmp(candidate) <= 0 {
				count++
			}
		}
		if count >= k && (best == nil || candidate.Cmp(best) < 0) {
			best = candidate
		}
	}
	if best == nil {
		return 0, len(rows), 0
	}
	radius = rationalCeiling(best)
	for _, s := range exact {
		f := rationalCeiling(s)
		if f < radius {
			below++
		} else if f == radius {
			equal++
		}
	}
	return radius, below, equal
}

// mustMinimalOuter checks exact enclosure and the closest representable directional endpoint.
// An exact rational comparison with the inward neighbor detects unnecessary Nextafter steps.
func mustMinimalOuter(t *testing.T, got float64, exact *big.Rat, up bool) {
	t.Helper()
	if math.IsInf(got, 0) || math.IsNaN(got) || (got == 0 && math.Signbit(got)) {
		t.Fatalf("invalid finite endpoint %g", got)
	}
	cmp := rat(got).Cmp(exact)
	if (up && cmp < 0) || (!up && cmp > 0) {
		t.Fatalf("endpoint %g rounded inward, up=%t", got, up)
	}
	inward := math.Inf(1)
	if up {
		inward = math.Inf(-1)
	}
	neighbor := math.Nextafter(got, inward)
	if math.IsInf(neighbor, 0) {
		return
	}
	cmp = rat(neighbor).Cmp(exact)
	if (up && cmp >= 0) || (!up && cmp <= 0) {
		t.Fatalf("endpoint %g has an unnecessarily outward step, up=%t", got, up)
	}
}

// mustOracle checks exact rank, attainable status, and rounded order-statistic diagnostics.
func mustOracle(t *testing.T, rows []conformal.Example, p conformal.Plan, r *conformal.FitResult) {
	t.Helper()
	k := exactRank(len(rows), p.Alpha)
	radius, below, equal := oracleRadius(rows, k)
	mustEqualInt(t, r.Count, len(rows), "count")
	mustEqualInt(t, r.Rank, k, "rank")
	mustEqualBool(t, r.Finite, k <= len(rows), "finite")
	mustFloat(t, r.Radius, radius, "radius")
	mustEqualInt(t, r.Below, below, "below")
	mustEqualInt(t, r.Equal, equal, "equal")
	if r.Finite && !(r.Below < k && k <= r.Below+r.Equal) {
		t.Fatal("rank not contained in its tie block")
	}
}

// stepContext cancels a real context on a deterministic Err checkpoint.
// It obeys persistent cancellation and does not use a timer, scheduler or goroutine.
// Each instance is owned by a single synchronous test call.
type stepContext struct {
	context.Context
	cancel context.CancelFunc
	stop   int
	calls  int
}

// Err observes the next logical checkpoint and cancels at the configured ordinal.
func (c *stepContext) Err() error {
	c.calls++
	if c.calls == c.stop {
		c.cancel()
	}
	return c.Context.Err()
}

// newStepContext creates a timer-free checkpoint observer; callers release it after the call.
func newStepContext(stop int) *stepContext {
	ctx, cancel := context.WithCancel(context.Background())
	return &stepContext{Context: ctx, cancel: cancel, stop: stop}
}

// roundedRat independently emulates one round-to-nearest binary64 operation on an exact rational.
// It is used only to classify representability of prescribed intermediates, not to construct outputs.
func roundedRat(x *big.Rat) (*big.Rat, bool) {
	f, _ := x.Float64()
	if math.IsInf(f, 0) {
		return nil, false
	}
	return rat(f), true
}

// admitsOuter independently decides whether the prescribed transform and outer endpoint fit binary64.
// It evaluates exact rational operations followed by explicit rational-to-binary64 rounding; the
// production kernel uses hardware floating-point operations. Endpoint correctness remains a separate
// minimal-neighbor comparison against the original exact sum. This prevents accepting arbitrary
// ErrNumeric failures merely because a generated input has large or widely separated exponents.
func admitsOuter(a, b float64, up bool) bool {
	x, y := rat(a), rat(b)
	exact := new(big.Rat).Add(x, y)
	// Check the mathematical directed endpoint range before emulating the intermediate domain.
	if (up && exact.Cmp(rat(math.MaxFloat64)) > 0) || (!up && exact.Cmp(rat(-math.MaxFloat64)) < 0) {
		return false
	}
	s, ok := roundedRat(exact)
	if !ok {
		return false
	}
	z, ok := roundedRat(new(big.Rat).Sub(s, x))
	if !ok {
		return false
	}
	back, ok := roundedRat(new(big.Rat).Sub(s, z))
	if !ok {
		return false
	}
	left, ok := roundedRat(new(big.Rat).Sub(x, back))
	if !ok {
		return false
	}
	right, ok := roundedRat(new(big.Rat).Sub(y, z))
	if !ok {
		return false
	}
	_, ok = roundedRat(new(big.Rat).Add(left, right))
	return ok
}
