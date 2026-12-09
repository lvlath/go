// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File test_helper_test.go centralizes external contract assertions and fixtures.
// All production behavior is exercised through cvd's exported API, without reflection.

package cvd_test

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/lvlath/go/market/cvd"
)

// track is a read-only fixture policy for the exchange-labeled tracking cases.
var track = cvd.Options{Method: cvd.ExchangeAggressor, UnknownPolicy: cvd.TrackUnknown}

// trade constructs one classified integer-quantity observation without conversion.
// Complexity: O(1) time and space; the side and quantity are preserved verbatim.
func trade(side cvd.Side, v uint64) cvd.Trade {
	return cvd.Trade{Side: side, Volume: v}
}

// anchors allocates a single explicitly anchored segment of length n.
// Complexity: O(n) output space and initialization time; n must be nonnegative.
func anchors(n int) []bool {
	r := make([]bool, n)
	if n > 0 {
		r[0] = true // No synthetic first record is created for an empty batch.
	}
	return r
}

// run computes a successful tracking result and terminates the owning test on failure.
// Complexity: O(n) time and output space, delegated to cvd.Compute.
func run(t *testing.T, ts []cvd.Trade, r []bool) *cvd.Result {
	t.Helper()
	v, e := cvd.Compute(context.Background(), ts, r, track)
	if e != nil || v.IsNil() {
		t.Fatalf("result=%v error=%v", v, e)
	}
	return v
}

// fail checks the canonical error identity, nil publication and input preservation.
// The context is first; snapshots cost O(n) space/time in the test only.
func fail(ctx context.Context, t *testing.T, ts []cvd.Trade, r []bool, o cvd.Options, w error) {
	t.Helper()
	beforeTrades, beforeReset := slices.Clone(ts), slices.Clone(r)
	v, e := cvd.Compute(ctx, ts, r, o)
	if !v.IsNil() || !errors.Is(e, w) {
		t.Fatalf("result=%v error=%v want nil and %v", v, e, w)
	}
	if !slices.Equal(ts, beforeTrades) || !slices.Equal(r, beforeReset) {
		t.Fatal("input mutation on failure")
	}
}

// equalChannel compares exact channel values and nilness, reporting the first mismatch.
// Complexity: O(n) time, O(1) space; no reflection or tolerance is needed for integers.
func equalChannel[T comparable](t *testing.T, name string, got, want []T) {
	t.Helper()
	if (got == nil) != (want == nil) || len(got) != len(want) {
		t.Fatalf("%s: length/nilness got=%d/%t want=%d/%t", name, len(got), got == nil, len(want), want == nil)
	}
	for i, value := range got {
		if value != want[i] {
			t.Fatalf("%s[%d]: got %v want %v", name, i, value, want[i])
		}
	}
}

// equal verifies all public result channels, their shapes, nilness and method.
// Complexity: O(n) time and O(1) space, with exact per-index diagnostics.
func equal(t *testing.T, a, b *cvd.Result) {
	t.Helper()
	if a.IsNil() || b.IsNil() {
		t.Fatalf("unexpected nil result: got=%v want=%v", a, b)
	}
	if a.Method != b.Method {
		t.Fatalf("method=%v want=%v", a.Method, b.Method)
	}
	equalChannel(t, "Delta", a.Delta, b.Delta)
	equalChannel(t, "Cumulative", a.Cumulative, b.Cumulative)
	equalChannel(t, "UnknownVolume", a.UnknownVolume, b.UnknownVolume)
	equalChannel(t, "Valid", a.Valid, b.Valid)
	equalChannel(t, "Complete", a.Complete, b.Complete)
}

// fixture constructs reproducible mixed-side flow and periodic explicit anchors.
// Complexity: O(n) time and space; interval must be positive, including empty cases.
func fixture(n int, interval int) ([]cvd.Trade, []bool) {
	ts := make([]cvd.Trade, n)
	r := anchors(n)
	for i := range ts {
		ts[i] = trade(cvd.Side(i%3), uint64(i%19+1)) // Include all three valid side codes.
		if i%interval == 0 {
			r[i] = true
		}
	}
	return ts, r
}

// countedContext triggers real context cancellation at a deterministic Err poll.
// It is confined to one Compute call and is not shared concurrently.
// Done and Deadline remain those of the embedded standard context.
type countedContext struct {
	context.Context
	cancel      context.CancelFunc
	calls, stop int
}

// Err cancels the underlying context at the selected checkpoint and returns its error.
// Complexity: O(1) test bookkeeping; cancellation remains observable through Done.
func (c *countedContext) Err() error {
	c.calls++
	if c.calls == c.stop {
		c.cancel()
	}
	return c.Context.Err()
}
