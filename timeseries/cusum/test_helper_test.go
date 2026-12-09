// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum_test verifies the public chronological detector contract.
// Fixtures and checks are self-contained; no internal test exports or reflection are used.

package cusum_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/lvlath/go/timeseries/cusum"
)

// mustErrorIs checks sentinel identity, including nil success, without inspecting message strings.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error = %v, want %v", err, target)
	}
}

// newStream constructs an admitted detector or fails the owning test immediately.
func newStream(t testing.TB, o cusum.Options) *cusum.Stream {
	t.Helper()
	s, err := cusum.New(o)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// equalEvent compares indices, sides, and exact binary64 score bits without reflection.
func equalEvent(a, b cusum.Event) bool {
	return a.Index == b.Index && a.Side == b.Side && math.Float64bits(a.Score) == math.Float64bits(b.Score)
}

// assertEvents checks chronological event identity and the non-nil success slice contract.
func assertEvents(t *testing.T, got, want []cusum.Event) {
	t.Helper()
	mustNilState(t, got, false, "successful event slice")
	mustEqualInt(t, len(got), len(want), "event count")
	for i := range got {
		if !equalEvent(got[i], want[i]) {
			t.Fatalf("event %d: %+v != %+v", i, got[i], want[i])
		}
	}
}

// stateBits extracts all version and floating-point fields for bitwise snapshot comparison.
func stateBits(s cusum.State) [7]uint64 {
	return [7]uint64{uint64(s.Version), math.Float64bits(s.Options.Center), math.Float64bits(s.Options.Scale), math.Float64bits(s.Options.Allowance), math.Float64bits(s.Options.Threshold), math.Float64bits(s.Positive), math.Float64bits(s.Negative)}
}

// assertState compares the absolute index and every numerical state bit, including signed zeros.
func assertState(t *testing.T, got, want cusum.State) {
	t.Helper()
	if got.Next != want.Next || stateBits(got) != stateBits(want) {
		t.Fatalf("state %+v != %+v", got, want)
	}
}

// mustDetect runs the event-only facade with an active context and requires full success.
func mustDetect(t *testing.T, x []float64, mask []bool, o cusum.Options) []cusum.Event {
	t.Helper()
	out, err := cusum.Detect(context.Background(), x, mask, o)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// replay consumes rows through the public Push API and checks the silent-event protocol.
func replay(t *testing.T, s *cusum.Stream, x []float64, mask []bool) []cusum.Event {
	t.Helper()
	out := []cusum.Event{}
	for i, v := range x {
		e, ok, err := s.Push(v, mask == nil || mask[i])
		if err != nil {
			t.Fatalf("row %d: %v", i, err)
		}
		if ok {
			out = append(out, e)
		} else if !equalEvent(e, cusum.Event{}) {
			t.Fatal("nonzero silent event", e)
		}
	}
	return out
}

// goldenOptions returns the canonical small dyadic validation configuration.
func goldenOptions() cusum.Options { return cusum.Options{Scale: 1, Allowance: .5, Threshold: 3} }

// goldenSeries returns fresh observations for the two-direction golden fixture.
func goldenSeries() []float64 { return []float64{1, 2, 2, -2, -2} }

// marketFixture is engineered signed return-like data in scale units, not market history.
// Fixed seed, alternating regimes and session gaps make every split reproducible.
func marketFixture(n int) ([]float64, []bool) {
	rng := rand.New(rand.NewSource(44016))
	x := make([]float64, n)
	mask := make([]bool, n)
	for i := range x {
		x[i] = float64(rng.Intn(9)-4)/4 + float64((i/37)%3-1)
		mask[i] = i%29 != 17
		if !mask[i] {
			x[i] = math.NaN()
		}
	}
	return x, mask
}

// Oracle uses rational operations and Rat.Float64, not the production limb
// representation, fast paths, or rounding helpers. It rounds only the declared boundaries.
// rat converts an admitted finite binary64 value to its exact independent rational value.
func rat(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }

// oracleRound rounds one exact expression once and canonicalizes zero independently of production.
func oracleRound(r *big.Rat) float64 {
	v, _ := r.Float64()
	if v == 0 {
		return 0
	}
	return v
}

// oracleAcc computes the rational three-term sum before clipping and rounding once.
func oracleAcc(a, z, k float64) float64 {
	r := new(big.Rat).Add(rat(a), rat(z))
	r.Sub(r, rat(k))
	if r.Sign() <= 0 {
		return 0
	}
	return oracleRound(r)
}

// oracleStep implements the external rational state transition without using production arithmetic.
func oracleStep(st cusum.State, x float64, valid bool) (cusum.State, cusum.Event, bool, error) {
	if st.Next == math.MaxInt64 {
		return st, cusum.Event{}, false, cusum.ErrRange
	}
	next := st
	next.Next++
	if !valid {
		next.Positive, next.Negative = 0, 0
		return next, cusum.Event{}, false, nil
	}
	if math.IsNaN(x) || math.IsInf(x, 0) {
		return st, cusum.Event{}, false, cusum.ErrValue
	}
	o := st.Options
	z := oracleRound(new(big.Rat).Quo(new(big.Rat).Sub(rat(x), rat(o.Center)), rat(o.Scale)))
	if math.IsInf(z, 0) {
		return st, cusum.Event{}, false, cusum.ErrRange
	}
	p, n := oracleAcc(st.Positive, z, o.Allowance), oracleAcc(st.Negative, -z, o.Allowance)
	if math.IsInf(p, 0) || math.IsInf(n, 0) {
		return st, cusum.Event{}, false, cusum.ErrRange
	}
	next.Positive, next.Negative = p, n
	var e cusum.Event
	switch {
	case p >= o.Threshold:
		e = cusum.Event{Index: st.Next, Side: cusum.Up, Score: p}
	case n >= o.Threshold:
		e = cusum.Event{Index: st.Next, Side: cusum.Down, Score: n}
	default:
		return next, e, false, nil
	}
	next.Positive, next.Negative = 0, 0
	return next, e, true, nil
}

// compareOracle compares error class, event bits, and committed state against the rational oracle.
func compareOracle(t *testing.T, s *cusum.Stream, x float64, valid bool) {
	t.Helper()
	before := s.Snapshot()
	want, e, ok, err := oracleStep(before, x, valid)
	got, gok, gerr := s.Push(x, valid)
	mustErrorIs(t, gerr, err)
	if gok != ok || !equalEvent(got, e) {
		t.Fatalf("input %g valid=%v before=%+v event=%+v/%v want=%+v/%v", x, valid, before, got, gok, e, ok)
	}
	assertState(t, s.Snapshot(), want)
}

// randomFinite generates finite binary64 encodings without excluding subnormal or extreme magnitudes.
func randomFinite(r *rand.Rand) float64 {
	return finiteFromBits(r.Uint64()) // Preserve signs and significands across the finite domain.
}

// finiteFromBits maps all exponent encodings to a finite binary64 for admitted oracle inputs.
// Non-finite observation payloads are supplied directly in tests that exercise ErrValue or masking.
func finiteFromBits(raw uint64) float64 {
	const fractionWidth = 52
	const allExponentBits = 0x7ff
	if raw>>fractionWidth&allExponentBits == allExponentBits {
		raw ^= uint64(1) << fractionWidth // Clear one exponent bit without perturbing the significand.
	}
	return math.Float64frombits(raw)
}

// positive produces a positive finite scale or threshold from the deterministic generator.
func positive(r *rand.Rand) float64 {
	v := math.Abs(randomFinite(r))
	if v == 0 {
		return math.SmallestNonzeroFloat64
	}
	return v
}

// pollContext cancels deterministically on a chosen Err call, not on wall time.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	calls, at int
}

// Err cancels on a deterministic logical poll, avoiding scheduler-dependent timeout tests.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// mustAnalyze requires a successful structured batch artifact and a non-nil event slice.
// It centralizes the admission assertion for tests that inspect both events and final state.
func mustAnalyze(t *testing.T, x []float64, valid []bool, opts cusum.Options) *cusum.Result {
	t.Helper()
	result, err := cusum.Analyze(context.Background(), x, valid, opts)
	if err != nil || result.IsNil() || result.Events == nil {
		t.Fatalf("Analyze returned %v, %v", result, err)
	}
	return result
}

// isNilLike recognizes the package's supported nil carriers without reflection.
// The concrete stream pointer, event slice, and structural core.Nilable interface have distinct nil policies.
func isNilLike(value any) bool {
	switch v := value.(type) {
	case nil:
		return true
	case interface{ IsNil() bool }:
		return v.IsNil()
	case *cusum.Stream:
		return v == nil
	case []cusum.Event:
		return v == nil
	default:
		return false // Unsupported value kinds are not assumed to be typed nil.
	}
}

// mustNilState checks absence independently of a success artifact's event count.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool compares an explicit protocol flag with operation-specific diagnostics.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt compares element counts or lengths without converting absolute int64 indices.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString compares domain identity metadata, never sentinel error messages.
func mustEqualString(t *testing.T, got, want string, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}
