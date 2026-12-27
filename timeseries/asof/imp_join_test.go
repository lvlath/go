// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// External contract tests defend the two different order keys, full admission,
// exact boundaries, cancellation, and detached ownership.
package asof_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/timeseries/asof"
)

// TestGoldenJoin anchors the canonical eight-decision witness and independent scan.
func TestGoldenJoin(t *testing.T) {
	observations := []asof.Observation{obs(3, 4, 0, true), obs(8, 8, 0, true), obs(5, 9, 3, true), obs(8, 10, 1, false), obs(8, 11, 2, true), obs(9, 14, 0, true)}
	queries := queriesAt(2, 4, 7, 9, 10, 11, 12, 14)
	want := []asof.Match{match(-1, 0, asof.Missing), match(0, 1, asof.Ready), match(0, 4, asof.Stale), match(1, 1, asof.Ready), match(3, 2, asof.Invalid), match(4, 3, asof.Ready), match(4, 4, asof.Stale), match(5, 5, asof.Stale)}
	mustMatches(t, mustJoin(t, observations, queries, 3), want, 6)
	compareOracle(t, observations, queries, 3)
}

// TestLateOlderPacket proves delivery recency cannot displace a newer event.
func TestLateOlderPacket(t *testing.T) {
	observations := []asof.Observation{obs(8, 8, 0, true), obs(5, 9, math.MaxUint64, true), obs(10, 15, 0, true)}
	mustMatches(t, mustJoin(t, observations, queriesAt(7, 9, 12, 15), 4), []asof.Match{match(-1, 0, asof.Missing), match(0, 1, asof.Ready), match(0, 4, asof.Ready), match(2, 5, asof.Stale)}, 3)
	mustMatches(t, mustJoin(t, observations, queriesAt(12), 4), []asof.Match{match(0, 4, asof.Ready)}, 2)
}

// TestInvalidRevisionMasksPrior keeps invalid winners in competition and forbids rollback.
func TestInvalidRevisionMasksPrior(t *testing.T) {
	observations := []asof.Observation{obs(8, 8, 0, true), obs(8, 9, 3, false), obs(8, 10, 2, true), obs(7, 11, 9, true), obs(8, 12, 3, false), obs(8, 13, math.MaxUint64, true), obs(8, 14, 0, true)}
	mustMatches(t, mustJoin(t, observations, queriesAt(8, 9, 10, 11, 12, 13, 14), 2), []asof.Match{match(0, 0, asof.Ready), match(1, 1, asof.Invalid), match(1, 2, asof.Invalid), match(1, 3, asof.Invalid), match(4, 4, asof.Invalid), match(5, 5, asof.Stale), match(5, 6, asof.Stale)}, 7)
}

// TestEqualTimeWholeBatch requires complete equal-availability batches and repeatable decisions.
func TestEqualTimeWholeBatch(t *testing.T) {
	observations := []asof.Observation{obs(1, 2, 0, true), obs(2, 5, math.MaxUint64, true), obs(4, 5, 0, true), obs(4, 5, 1, false), obs(4, 6, 1, false), obs(4, 7, 2, true)}
	mustMatches(t, mustJoin(t, observations, queriesAt(4, 5, 5, 6, 7), 3), []asof.Match{match(0, 3, asof.Ready), match(3, 1, asof.Invalid), match(3, 1, asof.Invalid), match(4, 2, asof.Invalid), match(5, 3, asof.Ready)}, 6)
}

// TestClockBeforeOrder pins per-row and cross-phase validation precedence and redaction.
func TestClockBeforeOrder(t *testing.T) {
	ctx := context.Background()
	// Each case contains either a dual violation at one row or a later error
	// that must not overtake the first row/phase error. Exact text pins redaction.
	cases := []struct {
		name         string
		observations []asof.Observation
		queries      []asof.Query
		want         error
		diagnostic   string
	}{
		{"event-negative", []asof.Observation{obs(900, 900, 0, true), obs(-987654, 0, 0, true)}, queriesAt(-999), asof.ErrClock, "asof: observations[1].EventNS: asof: inconsistent clock"},
		{"availability-before-event", []asof.Observation{obs(900, 900, 0, true), obs(111, 110, 0, true)}, nil, asof.ErrClock, "asof: observations[1].AvailableNS: asof: inconsistent clock"},
		{"negative-availability", []asof.Observation{obs(0, -987654, 0, true)}, nil, asof.ErrClock, "asof: observations[0].AvailableNS: asof: inconsistent clock"},
		{"delivery-order", []asof.Observation{obs(1, 900, 0, true), obs(2, 800, 0, true)}, queriesAt(-9), asof.ErrOrder, "asof: observations[1].AvailableNS: asof: input order"},
		{"event-order", []asof.Observation{obs(5, 9, 0, true), obs(4, 9, 9, true)}, nil, asof.ErrOrder, "asof: observations[1].EventNS: asof: input order"},
		{"revision-order", []asof.Observation{obs(4, 9, 9, true), obs(4, 9, 8, true)}, nil, asof.ErrOrder, "asof: observations[1].Revision: asof: input order"},
		{"duplicate-key", []asof.Observation{obs(4, 9, 9, true), obs(4, 9, 9, false)}, nil, asof.ErrOrder, "asof: observations[1].Revision: asof: input order"},
		{"earlier-order-before-later-clock", []asof.Observation{obs(4, 9, 9, true), obs(4, 8, 8, true), obs(-10, 10, 0, true)}, nil, asof.ErrOrder, "asof: observations[1].AvailableNS: asof: input order"},
		{"query-clock-before-order", nil, queriesAt(9, -987654), asof.ErrClock, "asof: queries[1].DecisionNS: asof: inconsistent clock"},
		{"query-first-clock", nil, queriesAt(-1), asof.ErrClock, "asof: queries[0].DecisionNS: asof: inconsistent clock"},
		{"query-order", nil, queriesAt(900, 899, -1), asof.ErrOrder, "asof: queries[1].DecisionNS: asof: input order"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mustFail(ctx, t, tc.observations, tc.queries, limits(3, len(tc.observations), len(tc.queries)), tc.want, tc.diagnostic)
		})
	}
}

// TestMaxIntAge exercises extreme clocks and exact subtraction without overflowing addition.
func TestMaxIntAge(t *testing.T) {
	const top = math.MaxInt64
	mustMatches(t, mustJoin(t, []asof.Observation{obs(0, 0, 0, true)}, queriesAt(0, top), top), []asof.Match{match(0, 0, asof.Ready), match(0, top, asof.Ready)}, 1)
	observations := []asof.Observation{obs(top-2, top-1, 0, true), obs(top-2, top, 1, false), obs(top-1, top, 0, true), obs(top, top, 0, true)}
	mustMatches(t, mustJoin(t, observations, queriesAt(top-2, top-1, top), top), []asof.Match{match(-1, 0, asof.Missing), match(0, 1, asof.Ready), match(3, 0, asof.Ready)}, 4)
	mustMatches(t, mustJoin(t, []asof.Observation{obs(top-1, top-1, 0, true)}, queriesAt(top-1, top), 2), []asof.Match{match(0, 0, asof.Ready), match(0, 1, asof.Ready)}, 1)
	mustMatches(t, mustJoin(t, []asof.Observation{obs(0, 0, 0, false)}, queriesAt(top), 0), []asof.Match{match(0, top, asof.Invalid)}, 1)
	mustMatches(t, mustJoin(t, []asof.Observation{obs(0, 0, 0, true)}, queriesAt(top), top-1), []asof.Match{match(0, top, asof.Stale)}, 1)
}

// TestBudgetBeforeScan rejects over-budget work before inspecting invalid rows.
func TestBudgetBeforeScan(t *testing.T) {
	ctx := context.Background()
	bad := []asof.Observation{obs(-99, 0, 0, true), obs(0, 0, 0, true)}
	queries := queriesAt(-99, 0)
	mustFail(ctx, t, bad, queries, asof.Options{MaxAgeNS: 0, MaxObservations: 1, MaxQueries: 1}, asof.ErrBudget, "asof: observations: asof: size budget")
	mustFail(ctx, t, bad, queries, asof.Options{MaxAgeNS: 0, MaxObservations: 2, MaxQueries: 1}, asof.ErrBudget, "asof: queries: asof: size budget")
	// Exact inclusive budgets succeed; a valid zero-age value is not absent.
	mustMatches(t, mustJoin(t, []asof.Observation{obs(0, 0, 0, true)}, queriesAt(0, 1), 0), []asof.Match{match(0, 0, asof.Ready), match(0, 1, asof.Stale)}, 1)
	// A deterministic poll count establishes that budget rejection precedes any row scan.
	p, cancel := newPollContext(100, nil)
	defer cancel(nil)
	mustFail(p, t, bad, queries, asof.Options{MaxAgeNS: 0, MaxObservations: 1, MaxQueries: 1}, asof.ErrBudget, "")
	mustEqualInt(t, p.calls, 2, "polls before rejected budget")
}

// TestOptionsAndContextPrecedence anchors missing context, cancellation causes and option field order.
func TestOptionsAndContextPrecedence(t *testing.T) {
	bad := []asof.Observation{obs(-1, 0, 0, true)}
	q := queriesAt(-1)
	mustFail(nil, t, bad, q, asof.Options{}, asof.ErrNilContext, "")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	mustFail(ctx, t, bad, q, asof.Options{}, context.Canceled, "")
	expired, stop := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer stop()
	mustFail(expired, t, bad, q, asof.Options{}, context.DeadlineExceeded, "")
	cause := errors.New("upstream stopped")
	withCause, stopCause := context.WithCancelCause(context.Background())
	stopCause(cause)
	got, err := asof.Join(withCause, bad, q, asof.Options{})
	mustNilState(t, got, true, "cause failure")
	mustErrorIs(t, err, context.Canceled)
	mustErrorIs(t, err, cause)
	cases := []struct {
		opts  asof.Options
		field string
	}{
		{asof.Options{MaxAgeNS: -1}, "MaxAgeNS"},
		{asof.Options{MaxObservations: 0, MaxQueries: 0}, "MaxObservations"},
		{asof.Options{MaxObservations: -1, MaxQueries: 1}, "MaxObservations"},
		{asof.Options{MaxObservations: 1, MaxQueries: 0}, "MaxQueries"},
		{asof.Options{MaxObservations: 1, MaxQueries: -1}, "MaxQueries"},
	}
	for _, tc := range cases {
		mustFail(context.Background(), t, bad, q, tc.opts, asof.ErrOptions, "asof: "+tc.field+": asof: invalid options")
	}
}

// TestQueryPrefix compares valid future suffix variants and rejects malformed unused rows.
func TestQueryPrefix(t *testing.T) {
	prefix := []asof.Observation{obs(0, 0, 0, true), obs(1, 2, 0, true), obs(1, 3, 1, false)}
	a := append(slices.Clone(prefix), obs(3, 5, 0, true), obs(4, 6, 0, true))
	b := append(slices.Clone(prefix), obs(1, 4, 2, true), obs(2, 5, 0, false), obs(5, 8, 0, true))
	q := queriesAt(0, 1, 2, 3, 3, 8)
	ra := mustJoin(t, a, q, 3)
	rb := mustJoin(t, b, q, 3)
	rp := mustJoin(t, prefix, q[:5], 3)
	if !slices.Equal(ra.Matches[:5], rb.Matches[:5]) || !slices.Equal(ra.Matches[:5], rp.Matches) {
		t.Fatal("future suffix altered early evidence")
	}
	if ra.Matches[5] == rb.Matches[5] {
		t.Fatal("fixture must change later evidence")
	}
	mustEqualInt(t, rp.Consumed, 3, "prefix count")
	for _, qs := range [][]asof.Query{nil, {}, q[:1]} {
		bad := append(slices.Clone(prefix), obs(6, 5, 0, true))
		mustFail(context.Background(), t, bad, qs, limits(3, len(bad), len(qs)), asof.ErrClock, "asof: observations[3].AvailableNS: asof: inconsistent clock")
		duplicate := append(slices.Clone(prefix), prefix[len(prefix)-1])
		mustFail(context.Background(), t, duplicate, qs, limits(3, len(duplicate), len(qs)), asof.ErrOrder, "asof: observations[3].Revision: asof: input order")
	}
}

// TestNilAt checks nil and extreme positional bounds without confusing Missing with absence.
func TestNilAt(t *testing.T) {
	var r *asof.JoinResult
	for _, target := range []*asof.JoinResult{r, {}, mustJoin(t, nil, nil, 0)} {
		for _, i := range []int{math.MinInt, -1, 0, math.MaxInt} {
			got, ok := target.At(i)
			if ok || got != (asof.Match{}) {
				t.Fatalf("At(%d) on empty: %v/%t", i, got, ok)
			}
		}
	}
	r = mustJoin(t, nil, queriesAt(0), 0)
	mustMatches(t, r, []asof.Match{match(-1, 0, asof.Missing)}, 0)
	for _, i := range []int{-1, 1, math.MaxInt} {
		got, ok := r.At(i)
		if ok || got != (asof.Match{}) {
			t.Fatalf("At(%d): %v/%t", i, got, ok)
		}
	}
}

// TestEmptyInputsAndZeroPayload separates empty success, missing evidence and valid numeric zero.
func TestEmptyInputsAndZeroPayload(t *testing.T) {
	for _, observations := range [][]asof.Observation{nil, {}, {obs(0, 0, 0, true)}} {
		for _, queries := range [][]asof.Query{nil, {}} {
			r := mustJoin(t, observations, queries, 0)
			mustMatches(t, r, []asof.Match{}, 0)
			if r == mustJoin(t, observations, queries, 0) {
				t.Fatal("empty result pointer reused")
			}
		}
	}
	observations := []asof.Observation{obs(0, 1, 0, true)}
	values := []float64{0}
	r := mustJoin(t, observations, queriesAt(0, 1), 1)
	missing, ok := r.At(0)
	if !ok || missing.Status != asof.Missing || missing.Index != -1 {
		t.Fatal("missing evidence misclassified")
	}
	ready, ok := r.At(1)
	if !ok || ready.Status != asof.Ready || ready.Index != 0 || values[ready.Index] != 0 {
		t.Fatal("valid numeric zero was lost")
	}
	mustMatches(t, mustJoin(t, []asof.Observation{obs(2, 2, 0, true)}, queriesAt(0, 2, 3), 0), []asof.Match{match(-1, 0, asof.Missing), match(0, 0, asof.Ready), match(0, 1, asof.Stale)}, 1)
}

// TestSessionRestart proves a new call cannot inherit evidence from another session.
func TestSessionRestart(t *testing.T) {
	old := mustJoin(t, []asof.Observation{obs(90, 91, 7, true)}, queriesAt(92), 100)
	fresh := mustJoin(t, []asof.Observation{obs(1, 2, 0, true)}, queriesAt(0, 2), 100)
	mustMatches(t, old, []asof.Match{match(0, 2, asof.Ready)}, 1)
	mustMatches(t, fresh, []asof.Match{match(-1, 0, asof.Missing), match(0, 1, asof.Ready)}, 1)
}

// TestCancelDuringInnerScan cancels at a deterministic inner-loop boundary, without wall-clock sleeps.
func TestCancelDuringInnerScan(t *testing.T) {
	// For n=1025, q=1: 3 admission polls, 5 observation-validation polls,
	// 1 phase gate, 1 query-validation poll, 1 phase gate, 1 outer scan poll,
	// then 5 inner polls. Cancel at inner cursor 256, not during validation.
	observations, queries := clockFixture(1025, 1, true)
	cause := errors.New("stop inner prefix scan")
	p, cancel := newPollContext(14, cause)
	defer cancel(nil)
	got, err := asof.Join(p, observations, queries, limits(10, len(observations), len(queries)))
	mustNilState(t, got, true, "inner scan cancellation")
	mustErrorIs(t, err, context.Canceled)
	mustErrorIs(t, err, cause)
	mustEqualInt(t, p.calls, 14, "inner scan cancellation poll")
}

// TestCancelAtEveryPhaseAndLoopBoundary covers all polls in the selected multi-loop fixture.
func TestCancelAtEveryPhaseAndLoopBoundary(t *testing.T) {
	observations, queries := clockFixture(513, 513, true)
	// Independently count the specified polling schedule for this fixture:
	// 5 phase gates, 3+3 validation polls, 3+3 scan polls, 1 final gate.
	const expectedPolls = 18
	opts := limits(3, len(observations), len(queries))
	p, stop := newPollContext(expectedPolls+1, nil)
	defer stop(nil)
	got, err := asof.Join(p, observations, queries, opts)
	if err != nil || got == nil {
		t.Fatalf("uncanceled: %v", err)
	}
	mustEqualInt(t, p.calls, expectedPolls, "complete poll schedule")
	for at := 1; at <= expectedPolls; at++ {
		t.Run(fmt.Sprintf("poll-%02d", at), func(t *testing.T) {
			p, cancel := newPollContext(at, nil)
			defer cancel(nil)
			mustFail(p, t, observations, queries, opts, context.Canceled, "")
			mustEqualInt(t, p.calls, at, "stop at first canceled poll")
		})
	}
}

// TestCancelEmptyBeforePublication rejects an empty result if the final cancellation gate fails.
func TestCancelEmptyBeforePublication(t *testing.T) {
	// Empty input still passes all phase gates and the final publication gate.
	p, cancel := newPollContext(6, nil)
	defer cancel(nil)
	mustFail(p, t, nil, nil, limits(0, 0, 0), context.Canceled, "")
}

// TestDetachedConcurrentReads checks parallel reads, independent calls and mutation after return.
func TestDetachedConcurrentReads(t *testing.T) {
	observations, queries := clockFixture(1024, 1024, true)
	beforeO, beforeQ := slices.Clone(observations), slices.Clone(queries)
	opts := limits(3, len(observations), len(queries))
	const workers = 4
	var results [workers]*asof.JoinResult
	var errs [workers]error
	var wg sync.WaitGroup
	for k := range results {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i], errs[i] = asof.Join(context.Background(), observations, queries, opts)
		}(k)
	}
	wg.Wait()
	for k, r := range results {
		if errs[k] != nil || r == nil {
			t.Fatalf("worker %d: %v", k, errs[k])
		}
	}
	if !slices.Equal(observations, beforeO) || !slices.Equal(queries, beforeQ) {
		t.Fatal("input mutated by Join")
	}
	original := slices.Clone(results[0].Matches)
	// Concurrent reads of a single published result are independent and stable.
	failures := make(chan int, workers)
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i, want := range original {
				got, ok := results[0].At(i)
				if !ok || got != want {
					failures <- i
					return
				}
			}
		}()
	}
	wg.Wait()
	close(failures)
	for i := range failures {
		t.Fatalf("concurrent read %d changed", i)
	}
	// Mutate only after every reader joins. No claim of concurrent-write safety.
	observations[0] = obs(0, 0, 0, false)
	queries[0].DecisionNS = 99
	copyValue, ok := results[0].At(0)
	if !ok {
		t.Fatal("At failed")
	}
	copyValue.Index = -42
	if copyValue == results[0].Matches[0] || !slices.Equal(original, results[0].Matches) {
		t.Fatal("result aliases input or At copy")
	}
	results[0].Matches[0] = asof.Match{}
	for _, r := range results[1:] {
		if !slices.Equal(original, r.Matches) {
			t.Fatal("calls share result backing storage")
		}
	}
	// A subsequent call has independent publication even if another result is altered.
	mustMatches(t, mustJoin(t, beforeO[:1], beforeQ[:1], 3), []asof.Match{match(0, 0, asof.Ready)}, 1)
}

// TestExhaustiveSmallOracle enumerates the bounded delivery-key domain against a full scan.
func TestExhaustiveSmallOracle(t *testing.T) {
	queries := queriesAt(0, 1, 2, 2, 3, 4)
	const expectedCorpus = 583569 // Checked independently from sum C(20,k)*2^k, k=0..5.
	count := enumerateSmall(func(observations []asof.Observation) {
		for _, age := range [...]int64{0, 1, 2, 3, 4, math.MaxInt64} {
			compareOracle(t, observations, queries, age)
		}
	})
	mustEqualInt(t, count, expectedCorpus, "exhaustive corpus size")
	t.Logf("verified %d groups, %d calls, %d matches", count, count*6, count*6*len(queries))
}

// TestLargeSparseAndDenseOracleAnchors checks large-shape witnesses independently at selected cutoffs.
func TestLargeSparseAndDenseOracleAnchors(t *testing.T) {
	// Dense and sparse full-prefix runs at two sizes. The slow oracle is used
	// only for selected anchor queries, not to turn the suite into O(n*q).
	for _, n := range []int{32768, 65536} {
		for _, q := range []int{n, n / 300} {
			observations, queries := clockFixture(n, q, true)
			r := mustJoin(t, observations, queries, 1)
			mustEqualInt(t, r.Consumed, n, "full-prefix consumption")
			for _, i := range []int{0, q / 2, q - 1} {
				want, _ := slowMatch(observations, queries[i].DecisionNS, 1)
				if r.Matches[i] != want {
					t.Fatalf("n=%d q=%d anchor %d", n, q, i)
				}
			}
		}
	}
}

// TestAllocationShape guards the full-call allocation count against accidental per-row storage.
func TestAllocationShape(t *testing.T) {
	for _, q := range []int{1, 256, 4096} {
		observations, queries := clockFixture(4096, q, true)
		opts := limits(2, len(observations), len(queries))
		var result *asof.JoinResult
		var err error
		allocs := testing.AllocsPerRun(20, func() { result, err = asof.Join(context.Background(), observations, queries, opts) })
		if err != nil || result == nil || result.Consumed != len(observations) {
			t.Fatalf("allocation fixture: %v", err)
		}
		// One result and one output buffer; allow stack allocation by the compiler.
		if allocs > 2 {
			t.Fatalf("q=%d unexpected allocations per call: %.2f", q, allocs)
		}
	}
}

// FuzzJoin generates bounded legal streams and malformed order to defend the public contract.
func FuzzJoin(f *testing.F) {
	f.Add([]byte{0, 0, 1, 1, 2, 0, 3, 1, 4}, uint8(3))
	f.Add([]byte{255, 0, 255, 1}, uint8(0))
	f.Add([]byte{}, uint8(255))
	f.Fuzz(func(t *testing.T, data []byte, maxAge uint8) {
		// Bound input and preserve strict delivery order by construction.
		// Equal-event revisits and decreasing revision priorities arise naturally.
		data = data[:min(len(data), 128)]
		observations := make([]asof.Observation, len(data))
		for i, v := range data {
			a := int64(i)
			e := int64(v) % (a + 1)
			observations[i] = obs(e, a, uint64(v>>1), v&1 == 1)
		}
		n := int64(len(data))
		queries := queriesAt(0, n/2, n/2, n, n+1)
		compareOracle(t, observations, queries, int64(maxAge))
		if len(observations) > 1 {
			swapped := slices.Clone(observations)
			swapped[0], swapped[1] = swapped[1], swapped[0]
			mustFail(context.Background(), t, swapped, queries, limits(int64(maxAge), len(swapped), len(queries)), asof.ErrOrder, "")
		}
	})
}
