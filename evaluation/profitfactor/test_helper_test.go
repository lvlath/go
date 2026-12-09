// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor_test verifies the public contract using independent arithmetic.
// This file centralizes independent arithmetic, result assertions and logical cancellation.
// AI-Hints: never compare exact money through floating-point conversion or use tolerances for PF.
package profitfactor_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/big"
	"slices"
	"testing"

	"github.com/lvlath/go/evaluation/profitfactor"
)

// mustErrorIs classifies a failure through the stable sentinel protocol.
// Time O(error chain depth); never match diagnostic text.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error = %v, want errors.Is(_, %v)", err, target)
	}
}

// mustResult compares all report fields and the exact binary64 payload.
// The explicit bit check distinguishes positive from negative zero; no tolerance applies.
func mustResult(t *testing.T, got *profitfactor.Result, err error, want profitfactor.Result) {
	t.Helper()
	if err != nil || got == nil {
		t.Fatalf("Compute = (%+v, %v), want successful result %+v", got, err, want)
	}
	if *got != want || math.Float64bits(got.Value) != math.Float64bits(want.Value) {
		t.Fatalf("result = %+v (bits %016x), want %+v (bits %016x)", *got, math.Float64bits(got.Value), want, math.Float64bits(want.Value))
	}
}

// mustFailure requires the expected sentinel and atomic nil-result publication.
// It never treats an undefined successful report as an error.
func mustFailure(t *testing.T, got *profitfactor.Result, err, target error) {
	t.Helper()
	mustErrorIs(t, err, target)
	if got != nil {
		t.Fatalf("failure published a result: %+v", got)
	}
}

// oracle computes an independent reference report for a closed-cycle fixture.
// Unlike production accumulation, it retains a signed negative total until finalization.
// Implementation:
//   - Stage 1: accumulate positive and signed negative PnL and all category counts.
//   - Stage 2: negate the wide signed loss total once and format exact decimal fields.
//   - Stage 3: classify empty/zero-loss states or compute the reference exact ratio.
//
// Behavior highlights:
//   - No production helper is invoked; mustNearestEven independently certifies rounding.
//
// Inputs:
//   - input: read-only int64 fixture; nil and empty are ordinary inputs.
//
// Returns:
//   - profitfactor.Result: reference fields with exact sums and a nearest-even payload.
//
// Determinism:
//   - Ascending input order, exact commutative sums, stable literal reason codes.
//
// Complexity:
//   - Time O(n), Space O(1) on fixed Go architectures excluding transient oracle allocations.
//
// Notes:
//   - This reference favors independent arithmetic over matching production allocation behavior.
//
// AI-Hints:
//   - Do not import private production helpers or use float64 sums as the monetary oracle.
func oracle(input []int64) profitfactor.Result {
	var profit, signedLoss big.Int
	var want profitfactor.Result
	for _, pnl := range input {
		if pnl > 0 {
			// Reference positive sum; allocation behavior is deliberately not optimized.
			profit.Add(&profit, big.NewInt(pnl))
			want.Wins++
		} else if pnl < 0 {
			// Retain the negative sign until all losses have been combined exactly.
			signedLoss.Add(&signedLoss, big.NewInt(pnl))
			want.Losses++
		} else {
			want.Flat++
		}
	}
	// Negation is now a big.Int operation, safe even for sums below MinInt64.
	loss := new(big.Int).Neg(&signedLoss)
	want.GrossProfitUnits = profit.String()
	want.GrossLossUnits = loss.String()
	switch {
	case len(input) == 0:
		want.Reason = "no_trades"
	case loss.Sign() == 0:
		want.Reason = "no_losses"
	default:
		want.Valid = true
		want.Value, _ = new(big.Rat).SetFrac(&profit, loss).Float64()
	}
	return want
}

// mustCanonical validates and parses a nonnegative canonical decimal monetary field.
// Time O(d) digit validation plus integer parsing, where d is the number of digits.
func mustCanonical(t *testing.T, value string) *big.Int {
	t.Helper()
	if value == "" || (len(value) > 1 && value[0] == '0') {
		t.Fatalf("noncanonical monetary string %q", value)
	}
	for _, digit := range value {
		if digit < '0' || digit > '9' {
			t.Fatalf("nondecimal monetary string %q", value)
		}
	}
	parsed, ok := new(big.Int).SetString(value, 10)
	if !ok || parsed.Sign() < 0 || parsed.String() != value {
		t.Fatalf("invalid monetary string %q", value)
	}
	return parsed
}

// mustNearestEven validates the exact nearest-even rounding cell of a defined PF.
// It independently checks the two adjacent binary64 midpoints without Rat.Float64.
// Implementation:
//   - Stage 1: validate the result domain and construct the exact rational P/L.
//   - Stage 2: obtain each adjacent float and form its exact midpoint with Value.
//   - Stage 3: require P/L to lie inside the cell; a boundary tie requires even bits.
//
// Behavior highlights:
//   - Positive zero is allowed when defined; negative zero, NaN and Inf are rejected.
//
// Inputs:
//   - t: owning test; got: admitted report; profit/loss: exact parsed monetary totals.
//
// Returns:
//   - No value; a violated rounding cell fails the test with the exact diagnostic.
//
// Determinism:
//   - Lower then upper adjacent float, exact comparisons and explicit parity test.
//
// Complexity:
//   - Time O(1), Space O(1) on fixed Go architectures for these bounded rational values.
//
// AI-Hints:
//   - A tolerance cannot distinguish a correct tie from a one-ULP error.
func mustNearestEven(t *testing.T, got *profitfactor.Result, profit, loss *big.Int) {
	t.Helper()
	if !got.Valid {
		return // Undefined status is checked by mustOracle, not by a rounding cell.
	}
	if loss.Sign() <= 0 || math.IsNaN(got.Value) || math.IsInf(got.Value, 0) || math.Signbit(got.Value) {
		t.Fatalf("invalid defined ratio: %+v", got)
	}
	// Both the mathematical ratio and the published float are represented exactly.
	exact := new(big.Rat).SetFrac(profit, loss)
	center := new(big.Rat).SetFloat64(got.Value)
	for _, neighbor := range []float64{math.Nextafter(got.Value, math.Inf(-1)), math.Nextafter(got.Value, math.Inf(1))} {
		if math.IsInf(neighbor, 0) {
			t.Fatalf("unreachable endpoint: %g", got.Value)
		}
		// The midpoint is rational arithmetic; no intermediate floating average occurs.
		midpoint := new(big.Rat).Add(center, new(big.Rat).SetFloat64(neighbor))
		midpoint.Quo(midpoint, big.NewRat(2, 1))
		cmp := exact.Cmp(midpoint)
		// A value outside the cell is incorrect; a tie belongs to the even endpoint.
		if (neighbor < got.Value && cmp < 0) || (neighbor > got.Value && cmp > 0) || (cmp == 0 && math.Float64bits(got.Value)&1 != 0) {
			t.Fatalf("ratio %s outside nearest-even cell of %.17g (midpoint %s)", exact, got.Value, midpoint)
		}
	}
}

// mustOracle checks arithmetic, status, classification, rounding and input ownership.
// It combines the independent signed-loss reference with exact midpoint certification.
// Implementation:
//   - Stage 1: clone the fixture and calculate the independent reference.
//   - Stage 2: invoke public Compute and compare all fields and exact float bits.
//   - Stage 3: check unchanged input, count partition, canonical strings and rounding cell.
//
// Inputs:
//   - t: owning test; input: read-only closed-cycle fixture.
//
// Returns:
//   - *profitfactor.Result: the verified caller-owned report, for further assertions.
//
// Errors:
//   - Any unexpected API error or contract violation fails the test.
//
// Complexity:
//   - Time O(n) on fixed architectures; cloning the fixture is deliberate O(n) test storage.
//
// AI-Hints:
//   - Check the integer evidence independently of the rounded ratio.
func mustOracle(t *testing.T, input []int64) *profitfactor.Result {
	t.Helper()
	// Record the original values before invoking the system under test.
	before := slices.Clone(input)
	want := oracle(input)
	got, err := profitfactor.Compute(context.Background(), input)
	mustResult(t, got, err, want)
	if !slices.Equal(input, before) {
		t.Fatal("Compute mutated the input")
	}
	if got.Wins+got.Losses+got.Flat != len(input) {
		t.Fatalf("counts do not partition %d trades: %+v", len(input), got)
	}
	// Parse canonical decimal strings to certify the output arithmetic domain.
	profit := mustCanonical(t, got.GrossProfitUnits)
	loss := mustCanonical(t, got.GrossLossUnits)
	if got.Valid != (loss.Sign() > 0) || math.IsNaN(got.Value) || math.IsInf(got.Value, 0) || math.Signbit(got.Value) {
		t.Fatalf("invalid status or noncanonical Value: %+v", got)
	}
	mustNearestEven(t, got, profit, loss)
	return got
}

// repeatTrades is deterministic and used only for fixture construction.
// All callers supply a nonempty pattern; the requested length is never shortened.
func repeatTrades(n int, pattern []int64) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = pattern[i%len(pattern)]
	}
	return out
}

// cancelAtCheck wraps a real cancelable context. On the chosen Err call it
// cancels the underlying context, keeping Done and Err consistent. Single-owner
// use makes cancellation tests deterministic without timers or scheduling races.
type cancelAtCheck struct {
	context.Context
	cancel context.CancelFunc
	at     int
	calls  int
}

// Err observes one logical checkpoint and cancels the real context at the selected call.
// Time O(1), Space O(1); the helper is used by a single synchronous Compute call.
func (c *cancelAtCheck) Err() error {
	c.calls++ // Count logical observations rather than wall-clock timing.
	if c.calls == c.at {
		c.cancel() // Cancel the real underlying context; Done and Err stay consistent.
	}
	return c.Context.Err()
}

// decodeTrades interprets complete eight-byte chunks as signed int64 bit patterns.
// The cap includes two checkpoint boundaries while bounding oracle cost.
func decodeTrades(t testing.TB, data []byte) []int64 {
	t.Helper()
	const maxTrades = 2049
	n := min(len(data)/8, maxTrades)
	out := make([]int64, n)
	if _, err := binary.Decode(data[:8*n], binary.LittleEndian, out); err != nil {
		t.Fatalf("decode trade fixture: %v", err)
	}
	return out
}

// encodeTrades produces portable fuzz seeds without signed-width conversions.
func encodeTrades(t testing.TB, values ...int64) []byte {
	t.Helper()
	out, err := binary.Append(nil, binary.LittleEndian, values)
	if err != nil {
		t.Fatalf("encode trade fixture: %v", err)
	}
	return out
}

// eachPermutation visits all positional permutations of a small fixture.
// It restores the working slice after each recursive branch.
func eachPermutation(input []int64, index int, visit func([]int64)) {
	if index == len(input) {
		visit(input)
		return
	}
	for i := index; i < len(input); i++ {
		input[index], input[i] = input[i], input[index] // Select this branch's next position.
		eachPermutation(input, index+1, visit)
		input[index], input[i] = input[i], input[index] // Restore before the next sibling.
	}
}

// eachJournal visits every positional sequence over alphabet up to maxLength.
// The callback consumes the temporary slice synchronously; retaining it requires a copy.
// Time O(sum(k^i), i=0..maxLength), excluding callback work, Space O(maxLength).
func eachJournal(alphabet []int64, maxLength int, visit func([]int64)) {
	var walk func([]int64)
	walk = func(input []int64) {
		visit(input) // Include every prefix, including the empty journal.
		if len(input) == maxLength {
			return
		}
		for _, pnl := range alphabet {
			walk(append(input, pnl)) // Siblings reuse the bounded working slice.
		}
	}
	walk(make([]int64, 0, maxLength))
}
