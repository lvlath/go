// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// These helpers use only public contracts. The oracle deliberately does not
// share the optimized comparison or rely on delivery order for tie-breaking.
package asof_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/lvlath/go/timeseries/asof"
)

func limits(age int64, n, q int) asof.Options {
	return asof.Options{MaxAgeNS: age, MaxObservations: max(n, 1), MaxQueries: max(q, 1)}
}

func queriesAt(times ...int64) []asof.Query {
	out := make([]asof.Query, len(times))
	for i, v := range times {
		out[i].DecisionNS = v
	}
	return out
}

func obs(event, available int64, revision uint64, valid bool) asof.Observation {
	return asof.Observation{EventNS: event, AvailableNS: available, Revision: revision, Valid: valid}
}

func match(index int, age int64, status asof.Status) asof.Match {
	return asof.Match{Index: index, AgeNS: age, Status: status}
}

func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error %v; want errors.Is(%v)", err, target)
	}
}

func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// mustNilState uses the concrete pointer and not reflective nil discovery.
func mustNilState(t *testing.T, r *asof.JoinResult, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, r == nil, wantNil, op)
}

// nolint:revive
func mustFail(t *testing.T, ctx context.Context, observations []asof.Observation, queries []asof.Query, opts asof.Options, want error, diagnostic string) {
	t.Helper()
	got, err := asof.Join(ctx, observations, queries, opts)
	mustNilState(t, got, true, "failed result")
	mustErrorIs(t, err, want)
	// Exact string assertions here check diagnostic redaction, not error classification.
	if diagnostic != "" {
		mustEqualString(t, err.Error(), diagnostic, "redacted diagnostic")
	}
}

func mustJoin(t *testing.T, observations []asof.Observation, queries []asof.Query, age int64) *asof.JoinResult {
	t.Helper()
	got, err := asof.Join(context.Background(), observations, queries, limits(age, len(observations), len(queries)))
	if err != nil || got == nil {
		t.Fatalf("join result=%v error=%v", got, err)
	}
	if got.Matches == nil || len(got.Matches) != len(queries) {
		t.Fatalf("invalid result shape: %+v", got)
	}
	return got
}

func mustMatches(t *testing.T, got *asof.JoinResult, want []asof.Match, consumed int) {
	t.Helper()
	if got == nil || got.Matches == nil {
		t.Fatal("expected detached non-nil result and matches")
	}
	mustEqualInt(t, len(got.Matches), len(want), "match length")
	mustEqualInt(t, got.Consumed, consumed, "consumed")
	for i, expected := range want {
		direct := got.Matches[i]
		viaAt, ok := got.At(i)
		if !ok || direct != expected || viaAt != expected {
			t.Fatalf("match %d: direct=%+v At=%+v/%t want=%+v", i, direct, viaAt, ok, expected)
		}
	}
}

// slowMatch scans the whole input for one decision. Unlike production, it does
// not maintain state across queries and explicitly compares availability as
// the final key component. The independent count includes every eligible row.
func slowMatch(observations []asof.Observation, decision, maxAge int64) (asof.Match, int) {
	index, consumed := -1, 0
	for i, candidate := range observations {
		if candidate.AvailableNS > decision {
			continue
		}
		consumed++
		if index < 0 {
			index = i
			continue
		}
		prior := observations[index]
		switch {
		case candidate.EventNS != prior.EventNS:
			if candidate.EventNS > prior.EventNS {
				index = i
			}
		case candidate.Revision != prior.Revision:
			if candidate.Revision > prior.Revision {
				index = i
			}
		case candidate.AvailableNS > prior.AvailableNS:
			index = i
		}
	}
	if index < 0 {
		return asof.Match{Index: -1, Status: asof.Missing}, consumed
	}
	chosen := observations[index]
	age := decision - chosen.EventNS
	var status asof.Status
	switch {
	case !chosen.Valid:
		status = asof.Invalid
	case age <= maxAge:
		status = asof.Ready
	default:
		status = asof.Stale
	}
	return asof.Match{Index: index, AgeNS: age, Status: status}, consumed
}

func compareOracle(t *testing.T, observations []asof.Observation, queries []asof.Query, age int64) {
	t.Helper()
	got := mustJoin(t, observations, queries, age)
	count := 0
	for i, q := range queries {
		want, n := slowMatch(observations, q.DecisionNS, age)
		count = n
		if got.Matches[i] != want {
			t.Fatalf("age limit=%d input=%+v query=%+v got=%+v want=%+v", age, observations, q, got.Matches[i], want)
		}
	}
	if got.Consumed != count {
		t.Fatalf("input=%+v queries=%+v consumed=%d want=%d", observations, queries, got.Consumed, count)
	}
}

// enumerateSmall visits all strictly ordered subsets of the 20 legal delivery
// keys on times 0..3 and revisions 0..1, with both validity choices for each
// selected key. It emits every size 0..5 without duplicate complete keys.
// Some combinations contain conflicting validity for repeated event/revision
// identities: the kernel cannot validate payload identity and still must obey
// the defined winner law for such structurally valid rows.
func enumerateSmall(visit func([]asof.Observation)) int {
	const grid, maxRows = 4, 5
	keys := make([]asof.Observation, 0, 20)
	for a := int64(0); a < grid; a++ {
		for e := int64(0); e <= a; e++ {
			for r := uint64(0); r < 2; r++ {
				keys = append(keys, obs(e, a, r, false))
			}
		}
	}
	var buffer [maxRows]asof.Observation
	count := 0
	var walk func(int, int)
	walk = func(start, depth int) {
		count++
		visit(buffer[:depth]) // Borrowed only during this synchronous visit.
		if depth == maxRows {
			return
		}
		for i := start; i < len(keys); i++ {
			buffer[depth] = keys[i]
			for _, valid := range [...]bool{false, true} {
				buffer[depth].Valid = valid
				walk(i+1, depth+1)
			}
		}
	}
	walk(0, 0)
	return count
}

// pollContext triggers real context cancellation on a chosen Err poll, not on
// wall-clock delays. It is deliberately single-owner, never shared across calls.
// Embedded Context provides valid Done/Deadline/Value behavior and cause lookup.
type pollContext struct {
	context.Context
	cancel    context.CancelCauseFunc
	cause     error
	at, calls int
}

func newPollContext(at int, cause error) (*pollContext, context.CancelCauseFunc) {
	ctx, cancel := context.WithCancelCause(context.Background())
	return &pollContext{Context: ctx, cancel: cancel, cause: cause, at: at}, cancel
}

func (p *pollContext) Err() error {
	p.calls++
	if p.calls == p.at {
		p.cancel(p.cause)
	}
	return p.Context.Err()
}

// clockFixture builds a regular causal stream for cancellation and scaling
// checks. When revisions is true, every second row is a revision
// delivered one tick later; lengths remain exactly the requested row count.
func clockFixture(n, q int, revisions bool) ([]asof.Observation, []asof.Query) {
	observations := make([]asof.Observation, n)
	for i := range observations {
		t := int64(i)
		if revisions && i%2 == 1 {
			observations[i] = obs(t-1, t, 1, true)
		} else {
			observations[i] = obs(t, t, 0, true)
		}
	}
	queries := make([]asof.Query, q)
	for i := range queries {
		// The requested fixture sizes fit int64 products by construction.
		if q > 1 {
			queries[i].DecisionNS = int64(i) * int64(n-1) / int64(q-1)
		} else {
			queries[i].DecisionNS = int64(n - 1)
		}
	}
	return observations, queries
}

func statusName(status asof.Status) string {
	switch status {
	case asof.Missing:
		return "Missing"
	case asof.Invalid:
		return "Invalid"
	case asof.Stale:
		return "Stale"
	case asof.Ready:
		return "Ready"
	default:
		return fmt.Sprintf("unclassified(%d)", status)
	}
}
