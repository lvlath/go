// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor_test exercises only the public realized-trade report contract.
// AI-Hints: compare money exactly, distinguish nil results from undefined ratios, and test cancellation without timers.
package profitfactor_test

import (
	"context"
	"encoding/json"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/evaluation/profitfactor"
)

// TestProfitFactor_GoldenOrdinary locks the ordinary exact monetary totals and all three sign categories.
func TestProfitFactor_GoldenOrdinary(t *testing.T) {
	got, err := profitfactor.Compute(context.Background(), []int64{200, -100, 0})
	mustResult(t, got, err, profitfactor.Result{Value: 2, Valid: true, GrossProfitUnits: "200", GrossLossUnits: "100", Wins: 1, Losses: 1, Flat: 1})
}

// TestProfitFactor_OnlyLosses distinguishes measured positive zero from an undefined ratio.
func TestProfitFactor_OnlyLosses(t *testing.T) {
	got, err := profitfactor.Compute(context.Background(), []int64{-3, -2})
	mustResult(t, got, err, profitfactor.Result{Valid: true, GrossProfitUnits: "0", GrossLossUnits: "5", Losses: 2})
}

// TestProfitFactor_NoLossesUndefined locks the reason, counts and exact sums for loss-free windows.
func TestProfitFactor_NoLossesUndefined(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input []int64
		want  profitfactor.Result
	}{
		{"wins", []int64{1, 2}, profitfactor.Result{Reason: "no_losses", GrossProfitUnits: "3", GrossLossUnits: "0", Wins: 2}},
		{"flat", []int64{0, 0}, profitfactor.Result{Reason: "no_losses", GrossProfitUnits: "0", GrossLossUnits: "0", Flat: 2}},
		{"mixed", []int64{0, 7, 0}, profitfactor.Result{Reason: "no_losses", GrossProfitUnits: "7", GrossLossUnits: "0", Wins: 1, Flat: 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := profitfactor.Compute(context.Background(), tc.input)
			mustResult(t, got, err, tc.want)
		})
	}
	if profitfactor.ReasonNoLosses != "no_losses" {
		t.Fatal("machine reason changed")
	}
}

// TestProfitFactor_EmptyNoTrades checks nil, empty and zero-length non-nil input parity.
func TestProfitFactor_EmptyNoTrades(t *testing.T) {
	for _, input := range [][]int64{nil, {}, make([]int64, 0, 8)} {
		got, err := profitfactor.Compute(context.Background(), input)
		mustResult(t, got, err, profitfactor.Result{Reason: "no_trades", GrossProfitUnits: "0", GrossLossUnits: "0"})
	}
	if profitfactor.ReasonNoTrades != "no_trades" {
		t.Fatal("machine reason changed")
	}
}

// TestProfitFactor_SingleTrades checks the full sign domain on singleton batches.
func TestProfitFactor_SingleTrades(t *testing.T) {
	for _, pnl := range []int64{1, -1, 0, math.MaxInt64, math.MinInt64} {
		mustOracle(t, []int64{pnl})
	}
}

// TestProfitFactor_MediumCentAudit checks deterministic large-batch cents against literal totals and an oracle.
func TestProfitFactor_MediumCentAudit(t *testing.T) {
	input := repeatTrades(10_000, []int64{2500, -1000, 0, 1500, -500})
	got, err := profitfactor.Compute(context.Background(), input)
	mustResult(t, got, err, profitfactor.Result{Value: 8.0 / 3, Valid: true, GrossProfitUnits: "8000000", GrossLossUnits: "3000000", Wins: 4000, Losses: 4000, Flat: 2000})
	mustOracle(t, input)
}

// TestProfitFactor_MediumSatoshiAudit checks exact monetary conservation across a large satoshi batch.
func TestProfitFactor_MediumSatoshiAudit(t *testing.T) {
	input := repeatTrades(12_000, []int64{120_000_000, -80_000_000, 30_000_000, -20_000_000, 0, 0})
	got, err := profitfactor.Compute(context.Background(), input)
	mustResult(t, got, err, profitfactor.Result{Value: 1.5, Valid: true, GrossProfitUnits: "300000000000", GrossLossUnits: "200000000000", Wins: 4000, Losses: 4000, Flat: 4000})
	mustOracle(t, input)
}

// TestProfitFactor_PermutationInvariance enumerates all 720 positional permutations of a six-trade journal.
func TestProfitFactor_PermutationInvariance(t *testing.T) {
	input := []int64{math.MaxInt64, math.MinInt64, 0, -9, 11, -1}
	want := *mustOracle(t, input)
	work := slices.Clone(input)
	visited := 0
	eachPermutation(work, 0, func(permutation []int64) {
		got := mustOracle(t, permutation)
		mustResult(t, got, nil, want)
		visited++
	})
	if visited != 720 || !slices.Equal(input, work) {
		t.Fatalf("permutation fixture failed: visited=%d", visited)
	}
}

// TestProfitFactor_TradeSubdivisionSemantics proves same-sign subdivision and rejects mixed-sign invariance.
func TestProfitFactor_TradeSubdivisionSemantics(t *testing.T) {
	base := mustOracle(t, []int64{10, -5})
	split := mustOracle(t, []int64{4, 6, -2, -3})
	want := *base
	want.Wins, want.Losses = 2, 2
	mustResult(t, split, nil, want)
	mixed := mustOracle(t, []int64{20, -10, -5})
	if mixed.Value != 4.0/3 || mixed.Value == base.Value {
		t.Fatalf("mixed-sign subdivision must change PF: %+v", mixed)
	}
	// Splitting only a win preserves PF but not win rate.
	winSplit := mustOracle(t, []int64{4, 6, -5})
	if winSplit.Value != base.Value || winSplit.Wins != 2 || winSplit.Losses != 1 {
		t.Fatalf("incorrect win subdivision: %+v", winSplit)
	}
}

// TestProfitFactor_ScaleInvariance checks an exactly representable positive unit change.
func TestProfitFactor_ScaleInvariance(t *testing.T) {
	base := mustOracle(t, []int64{13, -7, 5, -4, 0})
	scaled := mustOracle(t, []int64{1300, -700, 500, -400, 0})
	if math.Float64bits(base.Value) != math.Float64bits(scaled.Value) || base.Wins != scaled.Wins || base.Losses != scaled.Losses || base.Flat != scaled.Flat {
		t.Fatalf("scaling changed dimensionless metrics: %+v vs %+v", base, scaled)
	}
	if scaled.GrossProfitUnits != "1800" || scaled.GrossLossUnits != "1100" {
		t.Fatalf("scaled exact sums incorrect: %+v", scaled)
	}
}

// TestResult_IsNilInterface checks structural nilability independently of analytical Valid.
func TestResult_IsNilInterface(t *testing.T) {
	var typedNil *profitfactor.Result
	var nilable interface{ IsNil() bool } = typedNil
	if !nilable.IsNil() {
		t.Fatal("typed nil result must report nil")
	}
	for _, result := range []*profitfactor.Result{{}, mustOracle(t, nil), mustOracle(t, []int64{1, -1})} {
		nilable = result
		if nilable.IsNil() {
			t.Fatal("non-nil result must report non-nil regardless of Valid")
		}
	}
}

// TestProfitFactor_ContextAdmission checks failure precedence even for empty and extreme inputs.
func TestProfitFactor_ContextAdmission(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, release := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer release()
	for _, tc := range []struct {
		name string
		ctx  context.Context
		want error
	}{
		{"nil", nil, profitfactor.ErrNilContext},
		{"canceled", ctx, context.Canceled},
		{"expired", deadline, context.DeadlineExceeded},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, input := range [][]int64{nil, {}, {math.MinInt64, math.MaxInt64}, {1, 0}} {
				before := slices.Clone(input)
				got, err := profitfactor.Compute(tc.ctx, input)
				mustFailure(t, got, err, tc.want)
				if !slices.Equal(before, input) {
					t.Fatal("failed admission mutated trades")
				}
			}
		})
	}
}

// TestProfitFactor_CancellationCheckpoints forces real cancellation at deterministic scan and publication polls.
func TestProfitFactor_CancellationCheckpoints(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input []int64
		at    int
	}{
		{"first_scan", []int64{1, -1}, 2},
		{"index_1024", repeatTrades(2049, []int64{math.MaxInt64, math.MinInt64, 0}), 3},
		{"index_2048", repeatTrades(2049, []int64{1, -1}), 4},
		{"empty_publication", nil, 2},
		{"no_losses_publication", []int64{0, 1}, 3},
		{"only_losses_publication", []int64{-1}, 3},
		{"defined_publication", repeatTrades(2049, []int64{1, -1}), 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			stepped := &cancelAtCheck{Context: ctx, cancel: cancel, at: tc.at}
			before := slices.Clone(tc.input)
			got, err := profitfactor.Compute(stepped, tc.input)
			mustFailure(t, got, err, context.Canceled)
			if stepped.calls != tc.at || !slices.Equal(before, tc.input) {
				t.Fatalf("checkpoint mismatch or mutation: calls=%d want=%d", stepped.calls, tc.at)
			}
			mustOracle(t, tc.input) // A fresh call must not inherit canceled state.
		})
	}
}

// TestProfitFactor_Ownership checks detached results and caller-side mutation after successful calls.
func TestProfitFactor_Ownership(t *testing.T) {
	input := []int64{200, -100, 0}
	first := mustOracle(t, input)
	second := mustOracle(t, input)
	want := *first
	if first == second {
		t.Fatal("calls share a mutable result pointer")
	}
	input[0], input[1], input[2] = 0, 0, 0
	mustResult(t, first, nil, want)
	first.GrossProfitUnits = "999"
	first.Value, first.Wins, first.Valid = 123, 0, false
	mustResult(t, second, nil, want)
	mustOracle(t, input)
}

// TestProfitFactor_ConcurrentReadOnly shares only immutable input while mutating independently owned results.
func TestProfitFactor_ConcurrentReadOnly(t *testing.T) {
	input := repeatTrades(4097, []int64{math.MaxInt64, math.MinInt64, 0, 11, -5})
	want := oracle(input)
	for i := 0; i < 8; i++ {
		t.Run("reader", func(t *testing.T) {
			t.Parallel()
			got, err := profitfactor.Compute(context.Background(), input)
			mustResult(t, got, err, want)
			got.GrossLossUnits = "caller-owned"
		})
	}
}

// FuzzCompute explores arbitrary signed bit patterns, exact rounding and cancellation boundaries.
func FuzzCompute(f *testing.F) {
	f.Add([]byte{}, uint8(0))
	f.Add(encodeTrades(f, math.MinInt64), uint8(1))
	f.Add(encodeTrades(f, math.MaxInt64, math.MinInt64, 0, -1, 1), uint8(2))
	f.Add(encodeTrades(f, math.MaxInt64, math.MaxInt64, math.MaxInt64, math.MinInt64, math.MinInt64, math.MinInt64), uint8(0))
	f.Add(encodeTrades(f, 1<<53+1, -(1<<53)), uint8(1))
	f.Add(encodeTrades(f, 0, 0), uint8(2))
	// Include a complete checkpoint boundary in the deterministic seed corpus.
	f.Add(encodeTrades(f, repeatTrades(1025, []int64{math.MinInt64, 0, math.MaxInt64})...), uint8(3))
	f.Fuzz(func(t *testing.T, data []byte, mode uint8) {
		input := decodeTrades(t, data)
		want := *mustOracle(t, input)
		slices.Reverse(input)
		mustResult(t, mustOracle(t, input), nil, want)
		before := slices.Clone(input)
		switch mode % 4 {
		case 0:
			got, err := profitfactor.Compute(nil, input)
			mustFailure(t, got, err, profitfactor.ErrNilContext)
		case 1:
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			got, err := profitfactor.Compute(ctx, input)
			mustFailure(t, got, err, context.Canceled)
		default:
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			// Admission is poll 1; each nonempty block adds one poll, then publication.
			const blockSize = 1024
			polls := 2 + (len(input)+blockSize-1)/blockSize
			at := 2
			if mode%4 == 3 {
				at = polls // Also exercise cancellation after finalizing any status.
			}
			got, err := profitfactor.Compute(&cancelAtCheck{Context: ctx, cancel: cancel, at: at}, input)
			mustFailure(t, got, err, context.Canceled)
		}
		if !slices.Equal(input, before) {
			t.Fatal("failed Compute mutated input")
		}
	})
}

// TestProfitFactor_ExhaustiveSmallJournals enumerates every sequence of length at
// most four over a signed-extreme alphabet. This includes all sign transitions,
// zero-only prefixes and carry combinations without depending on random coverage.
func TestProfitFactor_ExhaustiveSmallJournals(t *testing.T) {
	const maxLength = 4
	alphabet := []int64{math.MinInt64, -7, -1, 0, 1, 7, math.MaxInt64}
	const expectedJournals = 2_801
	visited := 0
	eachJournal(alphabet, maxLength, func(input []int64) {
		mustOracle(t, input)
		visited++
	})
	if visited != expectedJournals {
		t.Fatalf("visited=%d want=%d", visited, expectedJournals)
	}
}

// TestProfitFactor_CancellationBlockBoundaries checks every observed poll for
// lengths immediately below, on and above two block boundaries, across statuses.
// It also anchors publication for sub-slices with a larger backing array.
func TestProfitFactor_CancellationBlockBoundaries(t *testing.T) {
	const blockSize = 1024
	for _, n := range []int{0, 1, blockSize - 1, blockSize, blockSize + 1, 2 * blockSize, 2*blockSize + 1} {
		for _, pattern := range [][]int64{{0}, {1, 0}, {math.MinInt64}, {math.MaxInt64, math.MinInt64, 0}} {
			backing := repeatTrades(n+2, pattern)
			input := backing[1 : n+1]
			before := slices.Clone(backing)
			want := oracle(input)
			// One admission, one scan poll per nonempty block, one publication.
			polls := 2 + (n+blockSize-1)/blockSize
			for at := 1; at <= polls; at++ {
				ctx, cancel := context.WithCancel(context.Background())
				stepped := &cancelAtCheck{Context: ctx, cancel: cancel, at: at}
				got, err := profitfactor.Compute(stepped, input)
				cancel() // Release the context even when the next assertion fails.
				mustFailure(t, got, err, context.Canceled)
				if stepped.calls != at || !slices.Equal(backing, before) {
					t.Fatalf("n=%d pattern=%v at=%d calls=%d: poll or ownership mismatch", n, pattern, at, stepped.calls)
				}
			}
			// A completed report remains detached after later cancellation.
			// Do not forbid extra successful polls: the contract sets a maximum gap.
			ctx, cancel := context.WithCancel(context.Background())
			got, err := profitfactor.Compute(ctx, input)
			cancel()
			mustResult(t, got, err, want)
			if !slices.Equal(backing, before) {
				t.Fatalf("n=%d pattern=%v: backing array changed", n, pattern)
			}
		}
	}
}

// TestProfitFactor_JSONRoundTripExactMoney verifies that transport preserves
// monetary text above 2^64 and does not convert undefined states into measured zero.
func TestProfitFactor_JSONRoundTripExactMoney(t *testing.T) {
	for _, trades := range [][]int64{nil, {0, 0}, {math.MinInt64}, {math.MaxInt64, math.MaxInt64, math.MaxInt64, math.MinInt64}} {
		original := mustOracle(t, trades)
		encoded, err := json.Marshal(original)
		if err != nil {
			t.Fatal(err)
		}
		// Decode the wire monetary fields independently as strings, not numbers.
		var wire struct {
			GrossProfitUnits string
			GrossLossUnits   string
		}
		if err := json.Unmarshal(encoded, &wire); err != nil {
			t.Fatal(err)
		}
		if wire.GrossProfitUnits != original.GrossProfitUnits || wire.GrossLossUnits != original.GrossLossUnits {
			t.Fatalf("transport lost exact monetary text: %s", encoded)
		}
		var decoded profitfactor.Result
		if err := json.Unmarshal(encoded, &decoded); err != nil {
			t.Fatal(err)
		}
		mustResult(t, &decoded, nil, *original)
	}
}

// TestProfitFactor_PooledCohorts verifies that exact pooled monetary totals,
// including a loss-free cohort, determine the ratio rather than a mean of PFs.
func TestProfitFactor_PooledCohorts(t *testing.T) {
	first := mustOracle(t, []int64{100, -50})
	second := mustOracle(t, []int64{50, -200})
	lossFree := mustOracle(t, []int64{100, 0})
	pooled := mustOracle(t, []int64{100, -50, 50, -200, 100, 0})
	mustResult(t, pooled, nil, profitfactor.Result{Value: 1, Valid: true, GrossProfitUnits: "250", GrossLossUnits: "250", Wins: 3, Losses: 2, Flat: 1})
	if lossFree.Valid || pooled.Value == (first.Value+second.Value)/2 {
		t.Fatal("pooled report lost denominator weighting or loss-free profit")
	}
}
