// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof_test verifies public facade equivalence and pointer nilability.
// Neither wrapper may introduce a second winner law or a weaker admission path.
package asof_test

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/lvlath/go/timeseries/asof"
)

// The structural interface is exactly the method set of graph/core.Nilable.
// A test of that method set does not create a graph dependency for scalar ASOF.
var _ interface{ IsNil() bool } = (*asof.JoinResult)(nil)

// TestJoinResultIsNil distinguishes pointer presence, position existence, and readiness.
func TestJoinResultIsNil(t *testing.T) {
	var absent *asof.JoinResult
	var nilable interface{ IsNil() bool } = absent
	if nilable == nil || !nilable.IsNil() {
		t.Fatal("typed nil must remain distinguishable inside a non-nil interface")
	}
	// Allocated zero-value, empty success and Missing are all present results.
	for _, r := range []*asof.JoinResult{{}, mustJoin(t, nil, nil, 0), mustJoin(t, nil, queriesAt(0), 0)} {
		nilable = r
		if nilable.IsNil() {
			t.Fatal("allocated result must not be nil")
		}
	}
	// Failed canonical and wrapper calls must all return a typed nil pointer.
	r, err := asof.JoinAt(nil, nil, 0, asof.Options{})
	mustErrorIs(t, err, asof.ErrNilContext)
	mustNilState(t, r, true, "JoinAt failure")
	r, err = asof.JoinExact(nil, nil, nil, 1, 1)
	mustErrorIs(t, err, asof.ErrNilContext)
	mustNilState(t, r, true, "JoinExact failure")
}

// TestJoinAtEquivalence compares each isolated decision with an independent full scan.
// It includes future suffixes, ties, all statuses, maximum clocks, and detached results.
func TestJoinAtEquivalence(t *testing.T) {
	observations := []asof.Observation{obs(1, 2, 0, true), obs(3, 3, 0, true), obs(1, 4, 9, true), obs(3, 5, 1, false), obs(3, 5, 2, true), obs(3, 6, 2, true), obs(7, 8, 0, false), obs(math.MaxInt64, math.MaxInt64, math.MaxUint64, true)}
	for _, age := range []int64{0, 2, math.MaxInt64} {
		for _, cutoff := range []int64{0, 2, 3, 4, 5, 6, 7, 8, math.MaxInt64} {
			opts := limits(age, len(observations), 1)
			want, count := slowMatch(observations, cutoff, age)
			r, err := asof.JoinAt(context.Background(), observations, cutoff, opts)
			if err != nil {
				t.Fatal(err)
			}
			mustMatches(t, r, []asof.Match{want}, count)
			other, err := asof.JoinAt(context.Background(), observations, cutoff, opts)
			if err != nil {
				t.Fatal(err)
			}
			// Mutate only after return; another result and the scalar At copy must survive.
			copyOfMatch, ok := r.At(0)
			r.Matches[0] = asof.Match{}
			if !ok || copyOfMatch != want {
				t.Fatal("At must return a value copy")
			}
			mustMatches(t, other, []asof.Match{want}, count)
		}
	}
}

// TestJoinExactEquivalence checks that exact age is not an availability-only join.
// Delayed valid rows remain Stale; delayed invalid winners remain Invalid.
func TestJoinExactEquivalence(t *testing.T) {
	observations := []asof.Observation{obs(1, 2, 0, true), obs(3, 3, 0, true), obs(3, 4, 1, false), obs(5, 5, 0, true), obs(5, 5, 1, true), obs(5, 6, 1, true)}
	queries := queriesAt(0, 2, 3, 4, 5, 5, 6, math.MaxInt64)
	for _, input := range [][]asof.Query{nil, {}, queries} {
		opts := limits(0, len(observations), len(input))
		r, err := asof.JoinExact(context.Background(), observations, input, opts.MaxObservations, opts.MaxQueries)
		if err != nil {
			t.Fatal(err)
		}
		want := mustJoin(t, observations, input, 0)
		mustMatches(t, r, want.Matches, want.Consumed)
		for i, q := range input {
			m, _ := slowMatch(observations, q.DecisionNS, 0)
			if r.Matches[i] != m {
				t.Fatalf("query %d: exact mismatch", i)
			}
		}
	}
}

// TestWrapperAdmissionParity verifies sentinels, diagnostic fields and atomic failure.
// Simultaneous violations ensure a facade cannot skip validation or reorder errors.
func TestWrapperAdmissionParity(t *testing.T) {
	ctx, cancel := context.WithCancelCause(context.Background())
	cause := errors.New("acquisition stopped")
	cancel(cause)
	expired, stop := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer stop()
	valid := []asof.Observation{obs(1, 1, 0, true)}
	badClock := []asof.Observation{obs(1, 1, 0, true), obs(8, 7, 0, true)}
	badOrder := []asof.Observation{obs(1, 1, 0, true), obs(1, 1, 0, false)}
	cases := []struct {
		name       string
		ctx        context.Context
		rows       []asof.Observation
		cutoff     int64
		maxN, maxQ int
		want       error
	}{
		{"nil", nil, badClock, -1, 0, 0, asof.ErrNilContext},
		{"cause", ctx, badClock, -1, 0, 0, context.Canceled},
		{"deadline", expired, badClock, -1, 0, 0, context.DeadlineExceeded},
		{"observation-options", context.Background(), badClock, -1, 0, 1, asof.ErrOptions},
		{"query-options", context.Background(), badClock, -1, 2, 0, asof.ErrOptions},
		{"budget-before-clock", context.Background(), badClock, -1, 1, 1, asof.ErrBudget},
		{"future-clock", context.Background(), badClock, 0, 2, 1, asof.ErrClock},
		{"future-order", context.Background(), badOrder, 0, 2, 1, asof.ErrOrder},
		{"query-clock", context.Background(), valid, -1, 1, 1, asof.ErrClock},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := asof.Options{MaxObservations: tc.maxN, MaxQueries: tc.maxQ}
			q := queriesAt(tc.cutoff)
			canonical, expected := asof.Join(tc.ctx, tc.rows, q, opts)
			mustNilState(t, canonical, true, "canonical")
			mustErrorIs(t, expected, tc.want)
			at, atErr := asof.JoinAt(tc.ctx, tc.rows, tc.cutoff, opts)
			exact, exactErr := asof.JoinExact(tc.ctx, tc.rows, q, tc.maxN, tc.maxQ)
			for _, r := range []*asof.JoinResult{at, exact} {
				mustNilState(t, r, true, "wrapper")
			}
			for _, err := range []error{atErr, exactErr} {
				mustErrorIs(t, err, tc.want)
				mustEqualString(t, err.Error(), expected.Error(), "diagnostic parity")
				if tc.name == "cause" {
					mustErrorIs(t, err, cause)
				}
			}
		})
	}
	// A one-query wrapper still rejects negative age and cannot hide invalid limits.
	r, err := asof.JoinAt(context.Background(), valid, 0, asof.Options{MaxAgeNS: -1})
	mustErrorIs(t, err, asof.ErrOptions)
	mustNilState(t, r, true, "negative age")
	// Exact mode retains query budget and query order checks for whole batches.
	r, err = asof.JoinExact(context.Background(), valid, queriesAt(0, 1), 1, 1)
	mustErrorIs(t, err, asof.ErrBudget)
	mustNilState(t, r, true, "exact query budget")
	r, err = asof.JoinExact(context.Background(), valid, queriesAt(1, 0), 1, 2)
	mustErrorIs(t, err, asof.ErrOrder)
	mustNilState(t, r, true, "exact query order")
}

// TestWrapperCancellationSchedule ensures forwarding does not add or remove context polls.
func TestWrapperCancellationSchedule(t *testing.T) {
	rows, _ := clockFixture(600, 1, true)
	queries := queriesAt(599)
	opts := limits(0, len(rows), len(queries))
	cause := errors.New("replay interrupted")
	// Every observed canonical poll is a deterministic cancellation point.
	probe, stop := newPollContext(math.MaxInt, cause)
	defer stop(nil)
	if _, err := asof.Join(probe, rows, queries, opts); err != nil {
		t.Fatal(err)
	}
	for at := 1; at <= probe.calls; at++ {
		for _, call := range []func(context.Context) (*asof.JoinResult, error){
			func(ctx context.Context) (*asof.JoinResult, error) { return asof.JoinAt(ctx, rows, 599, opts) },
			func(ctx context.Context) (*asof.JoinResult, error) {
				return asof.JoinExact(ctx, rows, queries, opts.MaxObservations, opts.MaxQueries)
			},
		} {
			ctx, cancel := newPollContext(at, cause)
			r, err := call(ctx)
			cancel(nil)
			mustNilState(t, r, true, "canceled wrapper")
			mustErrorIs(t, err, context.Canceled)
			mustErrorIs(t, err, cause)
			mustEqualInt(t, ctx.calls, at, "wrapper poll schedule")
		}
	}
}

// TestWrappersEmptyAndAllocation confirms empty success and bounded convenience costs.
// A single-query audit must not allocate workspace proportional to the input history.
func TestWrappersEmptyAndAllocation(t *testing.T) {
	ctx := context.Background()
	opts := asof.Options{MaxObservations: 1, MaxQueries: 1}
	at, err := asof.JoinAt(ctx, nil, 0, opts)
	if err != nil {
		t.Fatal(err)
	}
	mustMatches(t, at, []asof.Match{match(-1, 0, asof.Missing)}, 0)
	exact, err := asof.JoinExact(ctx, nil, nil, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	mustMatches(t, exact, nil, 0)

	// Reuse immutable input and policy; only the public call is measured.
	rows, queries := clockFixture(4096, 1, true)
	opts = limits(0, len(rows), len(queries))
	var result *asof.JoinResult
	for _, call := range []func() (*asof.JoinResult, error){
		func() (*asof.JoinResult, error) { return asof.JoinAt(ctx, rows, queries[0].DecisionNS, opts) },
		func() (*asof.JoinResult, error) {
			return asof.JoinExact(ctx, rows, queries, opts.MaxObservations, opts.MaxQueries)
		},
	} {
		allocs := testing.AllocsPerRun(20, func() { result, err = call() })
		if err != nil || result.IsNil() || result.Consumed != len(rows) || allocs > 2 {
			t.Fatalf("wrapper allocation/shape: result=%v err=%v allocations=%g", result, err, allocs)
		}
	}
	// IsNil is a scalar pointer test; storing a typed nil in an interface needs no allocation.
	var absent *asof.JoinResult
	var nilable interface{ IsNil() bool } = absent
	if allocs := testing.AllocsPerRun(20, func() { _ = nilable.IsNil() }); allocs != 0 {
		t.Fatalf("IsNil allocated %g times", allocs)
	}
}
