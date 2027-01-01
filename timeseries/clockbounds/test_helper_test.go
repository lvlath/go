// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds_test verifies public evidence contracts without internal access.
// This file provides typed assertions, deterministic datasets and an independent lattice oracle.
package clockbounds_test

import (
	"context"
	"errors"
	"math"
	"math/big"
	"slices"
	"testing"

	"github.com/lvlath/go/timeseries/clockbounds"
)

const (
	// nsPerSecond is the exact test-unit conversion for parts per billion.
	nsPerSecond = 1_000_000_000
	// checkpointRows fixes the external cancellation protocol under test.
	checkpointRows = 256
)

// mustErrorIs checks sentinel identity, never the human-readable error string.
// It preserves the caller's line in failure diagnostics.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want errors.Is(..., %v)", err, target)
	}
}

// isNilLike recognizes only interface nil and the explicit Nilable method set.
// Arbitrary typed-nil objects without this method are outside its test domain.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if v, ok := value.(interface{ IsNil() bool }); ok {
		return v.IsNil()
	}
	return false
}

// mustNilState checks the declared pointer-presence contract, not result readiness.
// It accepts a typed nil behind an interface without reflection.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool checks an exact logical invariant at the original call site.
// No truthiness or numeric conversion is permitted.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt checks exact counts or original coordinates without tolerance.
// It reports the field or operation that violated the contract.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString checks the versioned method identity exactly.
// It is not used for error classification.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// mustResult checks every scalar field of a detached published artifact.
// The explicit comparable type protects witnesses and status as well as endpoints.
func mustResult(t *testing.T, got *clockbounds.Result, err error, want clockbounds.Result) {
	t.Helper()
	if err != nil || got == nil {
		t.Fatalf("Estimate: result=%+v error=%v, want %+v", got, err, want)
	}
	if *got != want {
		t.Fatalf("Estimate: got %+v, want %+v", *got, want)
	}
}

// estimateWant evaluates the canonical public API and compares a complete artifact.
// The expectation is supplied by the test, not reconstructed from production helpers.
func estimateWant(t *testing.T, probes []clockbounds.Probe, opts clockbounds.Options, want clockbounds.Result) {
	t.Helper()
	got, err := clockbounds.Estimate(context.Background(), probes, opts)
	mustResult(t, got, err, want)
}

// probe constructs one explicit raw observation with separate delivery coordinates.
// It does not normalize invalid data; tests may deliberately supply any values.
func probe(seq uint64, sent, received, available, stamp, quantum int64) clockbounds.Probe {
	return clockbounds.Probe{Sequence: seq, SentNS: sent, ReceivedNS: received,
		AvailableNS: available, StampNS: stamp, QuantumNS: quantum}
}

// repeatedProbes produces n simultaneous, exactly ordered point observations.
// Its O(n) fixture allocation is external to the measured kernel.
func repeatedProbes(n int) []clockbounds.Probe {
	rows := make([]clockbounds.Probe, 0, n)
	var seq uint64
	for i := 0; i < n; i++ {
		seq++ // Avoid a signed-to-unsigned conversion; n is a bounded fixture size.
		rows = append(rows, probe(seq, 100, 100, 100, 100, 1))
	}
	return rows
}

// pollContext cancels on a specified Err call, independent of the wall clock.
// It is single-owner test state and closes Done at the first observed cancellation.
// Embedding Background supplies the remaining context methods without a timer.
type pollContext struct {
	context.Context
	done    chan struct{}
	stop    int
	calls   int
	stopped bool
}

// newPollContext creates a deterministic cancellation fixture; stop=0 never cancels.
// The caller owns it and must not share it between goroutines.
func newPollContext(stop int) *pollContext {
	return &pollContext{Context: context.Background(), done: make(chan struct{}), stop: stop}
}

// Done returns the channel closed by the logical cancellation trigger.
// Its identity is stable throughout a call.
func (c *pollContext) Done() <-chan struct{} { return c.done }

// Err observes one logical poll and activates the configured cancellation once.
// All later polls preserve context.Canceled and do not close the channel again.
func (c *pollContext) Err() error {
	c.calls++
	if !c.stopped && c.stop > 0 && c.calls >= c.stop {
		c.stopped = true
		close(c.done)
	}
	if c.stopped {
		return context.Canceled
	}
	return nil
}

// visitTrajectories enumerates an independent half-nanosecond offset lattice.
// Adjacent integer local times can change offset by -1, 0 or +1 half-nanosecond,
// representing exactly the grid trajectories with a 500,000,000 ppb slope bound.
// The fixed five-coordinate path is copied by value; there is no interval arithmetic.
func visitTrajectories(visit func([5]int64)) {
	var walk func([5]int64, int)
	walk = func(path [5]int64, next int) {
		if next == len(path) {
			visit(path)
			return
		}
		for change := int64(-1); change <= 1; change++ {
			path[next] = path[next-1] + change
			walk(path, next+1)
		}
	}
	for initial := int64(-4); initial <= 4; initial++ {
		walk([5]int64{initial}, 1)
	}
}

// observedByOracle checks whether any creation instant and true integer stamp
// in a probe's bucket agree with the given physical path on the finer lattice.
// It enumerates raw observations directly, not d, L, U or endpoint extrema.
func observedByOracle(p clockbounds.Probe, path [5]int64) bool {
	const latticeScale = 2 // Offset coordinates are half nanoseconds.
	for creation := p.SentNS; creation <= p.ReceivedNS; creation++ {
		for truth := p.StampNS; truth < p.StampNS+p.QuantumNS; truth++ {
			if latticeScale*creation+path[creation] == latticeScale*truth {
				return true
			}
		}
	}
	return false
}

const (
	// nsPerMS converts the documented example transport measurements into nanoseconds.
	nsPerMS = 1_000_000
	// stampQuantumNS models a remote source publishing integer milliseconds.
	stampQuantumNS = nsPerMS
)

// transportSample is an engineered replay record in milliseconds, not live telemetry.
// Forward and return delays are independently specified; decode delays availability.
type transportSample struct {
	forward, back, decode int64
}

// transportTrace constructs reproducible two-way observations for practical examples.
// The hidden true stamp is generated at send+forward with a fixed offset, then
// rounded down. The caller must choose spacing larger than receipt/decode delays
// to obtain delivery order. These small fixture values cannot overflow int64.
// No transport measurements are inferred by the library.
func transportTrace(samples []transportSample, spacingMS, offsetMS int64) []clockbounds.Probe {
	rows := make([]clockbounds.Probe, 0, len(samples))
	var seq uint64
	var sentMS int64
	for _, s := range samples {
		seq++
		// The fixture supplies physical delays solely to construct an auditable input.
		createdNS := (sentMS + s.forward + offsetMS) * nsPerMS
		stampNS := (createdNS / stampQuantumNS) * stampQuantumNS
		receivedMS := sentMS + s.forward + s.back
		rows = append(rows, probe(seq, sentMS*nsPerMS, receivedMS*nsPerMS,
			(receivedMS+s.decode)*nsPerMS, stampNS, stampQuantumNS))
		sentMS += spacingMS
	}
	return rows
}

// benchmarkFixture constructs an exact-size cohort and an independent expected result.
// At 50% rejection, one quarter is old, one quarter is slow; the rest are point
// observations at the same instant with a one-nanosecond drift allowance.
// A final contradictory stamp is optional and must survive complete reduction.
func benchmarkFixture(n int, halfRejected, lastConflict bool) ([]clockbounds.Probe, clockbounds.Options, clockbounds.Result) {
	rows := repeatedProbes(n)
	opts := clockbounds.Options{AtNS: 101, MaxAgeNS: 1, MaxRTTNS: 1, DriftPPB: 1, MinProbes: 1}
	want := clockbounds.Result{Status: clockbounds.Bounded, Used: n, LowerNS: -1, UpperNS: 1, AtNS: 101}
	if halfRejected {
		for i := 0; i < n/2; i++ {
			if i < n/4 {
				// Delayed availability does not make the ancient receipt fresh.
				rows[i] = probe(rows[i].Sequence, 0, 0, 100, 0, 1)
			} else {
				// Equal availability; these rows fail RTT rather than age.
				rows[i] = probe(rows[i].Sequence, 0, 100, 100, 100, 1)
			}
		}
		want.Used = n / 2
		want.TooOld, want.TooSlow = n/4, n/4
		want.LowerIndex, want.UpperIndex = n/2, n/2
	}
	if lastConflict {
		rows[n-1].StampNS = 110
		want.Status = clockbounds.Conflict
		want.LowerNS, want.LowerIndex = 9, n-1
	}
	return rows, opts, want
}

// rationalEndpoints computes the exact contract via signed rational endpoint rounding.
// Unlike the kernel, it never rounds an intermediate drift allowance. Instead,
// it rounds the complete lower expression down and upper expression up using
// Euclidean division, which is an independent route to the integer envelope.
func rationalEndpoints(p clockbounds.Probe, opts clockbounds.Options) (*big.Int, *big.Int) {
	// Form a rational elapsed duration, then multiply by the exact rational rate.
	delta := new(big.Rat).Sub(new(big.Rat).SetInt64(opts.AtNS), new(big.Rat).SetInt64(p.SentNS))
	rate := new(big.Rat).SetFrac(big.NewInt(int64(opts.DriftPPB)), big.NewInt(nsPerSecond))
	drift := new(big.Rat).Mul(delta, rate)
	// Round the complete signed endpoints, not the drift itself.
	low := new(big.Rat).Sub(new(big.Rat).SetInt64(p.StampNS), new(big.Rat).SetInt64(p.ReceivedNS))
	low.Sub(low, drift)
	high := new(big.Rat).Add(new(big.Rat).SetInt64(p.StampNS), new(big.Rat).SetInt64(p.QuantumNS))
	high.Sub(high, new(big.Rat).SetInt64(1))
	high.Sub(high, new(big.Rat).SetInt64(p.SentNS))
	high.Add(high, drift)
	// Div uses floor for a positive denominator; ceil(x) = -floor(-x).
	lower := new(big.Int).Div(low.Num(), low.Denom())
	upper := new(big.Int).Div(new(big.Int).Neg(high.Num()), high.Denom())
	return lower, upper.Neg(upper)
}

// rationalExpected reduces independent rational endpoints for an entirely accepted cohort.
// It is deliberately allocation-heavy test code, not a second production algorithm.
func rationalExpected(rows []clockbounds.Probe, opts clockbounds.Options) (clockbounds.Result, error) {
	result := clockbounds.Result{Used: len(rows), AtNS: opts.AtNS, LowerIndex: -1, UpperIndex: -1}
	// The empty accepted cohort has no numerical endpoints; never dereference absent extrema.
	if len(rows) == 0 {
		result.Status = clockbounds.Insufficient
		return result, nil
	}
	// Seed from the first real observation, not a synthetic zero or nil bound.
	lo, hi := rationalEndpoints(rows[0], opts)
	result.LowerIndex, result.UpperIndex = 0, 0
	for i := 1; i < len(rows); i++ {
		l, u := rationalEndpoints(rows[i], opts)
		// Strict comparisons retain the earliest witness independently on both sides.
		if l.Cmp(lo) > 0 {
			lo, result.LowerIndex = l, i
		}
		if u.Cmp(hi) < 0 {
			hi, result.UpperIndex = u, i
		}
	}
	if !lo.IsInt64() || !hi.IsInt64() {
		return clockbounds.Result{}, clockbounds.ErrRange
	}
	result.LowerNS, result.UpperNS = lo.Int64(), hi.Int64()
	switch {
	case lo.Cmp(hi) > 0:
		result.Status = clockbounds.Conflict
	case result.Used < opts.MinProbes:
		result.Status = clockbounds.Insufficient
	default:
		result.Status = clockbounds.Bounded
	}
	return result, nil
}

// wideBenchmarkFixture loads a 93-bit drift product on every accepted row.
// The independent identity ceil(M*(1e9-1)/1e9)=M-floor(M/1e9) fixes the result.
func wideBenchmarkFixture(n int) ([]clockbounds.Probe, clockbounds.Options, clockbounds.Result) {
	const m = int64(math.MaxInt64)
	rows := repeatedProbes(n)
	for i := range rows {
		rows[i] = probe(rows[i].Sequence, 0, 0, 0, 0, 1)
	}
	opts := clockbounds.Options{AtNS: m, MaxAgeNS: m, MaxRTTNS: 1, DriftPPB: nsPerSecond - 1, MinProbes: 1}
	const drift = m - m/nsPerSecond
	return rows, opts, clockbounds.Result{Status: clockbounds.Bounded, Used: n, LowerNS: -drift, UpperNS: drift, AtNS: m}
}

// mustProbesUnchanged compares the borrowed backing array with a detached snapshot.
// It detects reordered, normalized or overwritten evidence through the public call.
// Complexity: O(n) exact scalar comparisons and O(1) additional comparison storage.
func mustProbesUnchanged(t *testing.T, got, want []clockbounds.Probe) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("input mutated: got %+v want %+v", got, want)
	}
}

// fixtureEventReady applies a caller-owned freshness gate to already translated bounds.
// It is intentionally restricted to representable, nonnegative local fixture coordinates;
// it is not an exported clock conversion, nor does it establish source provenance.
// Implementation: check event availability, then require the entire ordered interval to
// lie inside the freshness window and no later than physical receipt.
// Inputs: low/high, received/available and cutoff/window endpoints in local nanoseconds.
// Returns: true only for complete causal containment; false for missing/invalid evidence.
// Complexity: O(1) time and space; comparisons do not subtract potentially wide values.
func fixtureEventReady(low, high, received, available, cutoff, windowStart int64) bool {
	return low >= 0 && low <= high && windowStart <= cutoff &&
		received <= available && available <= cutoff &&
		low >= windowStart && high <= received
}
