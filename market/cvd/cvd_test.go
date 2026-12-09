// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File cvd_test.go verifies batch laws, ownership and deterministic cancellation.
// The public facade is the only entry to the production kernel.

package cvd_test

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/market/cvd"
)

// TestCVD_GoldenDeltaAndCompleteness fixes all five channels for the normative mixed-side prefix.
// Known trades after Unknown cannot restore completeness.
func TestCVD_GoldenDeltaAndCompleteness(t *testing.T) {
	ts := []cvd.Trade{trade(cvd.Buy, 5), trade(cvd.Sell, 3), trade(cvd.Unknown, 2), trade(cvd.Buy, 1)}
	equal(t, run(t, ts, anchors(4)), &cvd.Result{Delta: []int64{5, -3, 0, 1}, Cumulative: []int64{5, 2, 2, 3}, UnknownVolume: []uint64{0, 0, 2, 2}, Valid: []bool{true, true, true, true}, Complete: []bool{true, true, false, false}, Method: track.Method})
}

// TestCVD_ResetAndZeroVolume proves reset-before-record and zero-volume neutrality.
// The second segment starts complete even though the preceding segment was incomplete.
func TestCVD_ResetAndZeroVolume(t *testing.T) {
	equal(t, run(t, []cvd.Trade{trade(cvd.Unknown, 2), trade(cvd.Unknown, 0), trade(cvd.Sell, 4)}, []bool{true, true, false}), &cvd.Result{Delta: []int64{0, 0, -4}, Cumulative: []int64{0, 0, -4}, UnknownVolume: []uint64{2, 0, 0}, Valid: []bool{true, true, true}, Complete: []bool{false, true, true}, Method: track.Method})
}

// TestCVD_PolicyAndEnumsErrors checks explicit provenance and enum admission, including empty batches.
// RejectUnknown rejects zero-volume observations rather than silently discarding them.
func TestCVD_PolicyAndEnumsErrors(t *testing.T) {
	ctx := context.Background()
	for _, o := range []cvd.Options{{}, {Method: 9}, {Method: 1, UnknownPolicy: 9}} {
		fail(ctx, t, nil, nil, o, cvd.ErrInvalidOption)
	}
	fail(ctx, t, []cvd.Trade{trade(cvd.Unknown, 0)}, anchors(1), cvd.Options{Method: 1}, cvd.ErrSide)
	fail(ctx, t, []cvd.Trade{trade(9, 0)}, anchors(1), track, cvd.ErrSide)
	for m := cvd.ExchangeAggressor; m <= cvd.IntrabarProxy; m++ {
		r, e := cvd.Compute(ctx, nil, nil, cvd.Options{Method: m})
		if e != nil || r.Method != m {
			t.Fatal(r, e)
		}
	}
}

// TestCVD_ShapeAndAnchorErrors checks length semantics and the mandatory first anchor.
// Empty successful batches own non-nil channels.
func TestCVD_ShapeAndAnchorErrors(t *testing.T) {
	ctx := context.Background()
	ts := []cvd.Trade{trade(cvd.Buy, 1)}
	fail(ctx, t, ts, nil, track, cvd.ErrShape)
	fail(ctx, t, nil, []bool{true}, track, cvd.ErrShape)
	fail(ctx, t, ts, []bool{false}, track, cvd.ErrAnchor)
	r := run(t, nil, nil)
	if r.Delta == nil || r.Cumulative == nil || r.UnknownVolume == nil || r.Valid == nil || r.Complete == nil || len(r.Delta) != 0 {
		t.Fatal(r)
	}
}

// TestResult_IsNilInterface checks structural compatibility with the Nilable method set.
// Typed nil and non-nil empty values have different pointer semantics.
func TestResult_IsNilInterface(t *testing.T) {
	var r *cvd.Result
	var v interface{ IsNil() bool } = r
	if v == nil || !v.IsNil() || (&cvd.Result{}).IsNil() {
		t.Fatal("typed nil or zero-value result contract")
	}
	// A successful empty computation has a non-nil pointer and non-nil channels.
	empty := run(t, nil, nil)
	v = empty
	if v.IsNil() || empty.Delta == nil || empty.Complete == nil {
		t.Fatal("computed empty result is not nil")
	}
}

// TestCVD_PrefixReplicationInvariance compares all channels after suffix extension and true segment splitting.
// No synthetic reset inside an existing segment is introduced.
func TestCVD_PrefixReplicationInvariance(t *testing.T) {
	ts, r := fixture(80, 20)
	a := run(t, ts, r)
	for _, end := range []int{1, 19, 20, 45, 79} {
		b := run(t, ts[:end], r[:end])
		equal(t, b, &cvd.Result{Delta: a.Delta[:end], Cumulative: a.Cumulative[:end], UnknownVolume: a.UnknownVolume[:end], Valid: a.Valid[:end], Complete: a.Complete[:end], Method: a.Method})
	}
	for start := 0; start < 80; start += 20 {
		end := start + 20
		equal(t, run(t, ts[start:end], r[start:end]), &cvd.Result{Delta: a.Delta[start:end], Cumulative: a.Cumulative[start:end], UnknownVolume: a.UnknownVolume[start:end], Valid: a.Valid[start:end], Complete: a.Complete[start:end], Method: a.Method})
	}
}

// TestCVD_Context fixes entry, periodic and final cancellation behavior without timers.
// Every failure must discard the complete batch, including an empty result.
func TestCVD_Context(t *testing.T) {
	fail(nil, t, nil, nil, cvd.Options{}, cvd.ErrNilContext)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	fail(ctx, t, nil, nil, cvd.Options{}, context.Canceled)
	// An already expired deadline is distinct from explicit cancellation.
	deadline, release := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer release()
	fail(deadline, t, nil, nil, cvd.Options{}, context.DeadlineExceeded)

	// Each row specifies the required number of Err polls on success.
	// Entry + pre-record polls at 0, 1024, ... + publication.
	for _, tc := range []struct{ n, polls int }{{0, 2}, {1, 3}, {1023, 3}, {1024, 3}, {1025, 4}, {2050, 5}} {
		t.Run(fmt.Sprintf("records=%d", tc.n), func(t *testing.T) {
			ts, r := fixture(tc.n, 100)
			for stop := 1; stop <= tc.polls; stop++ {
				base, release := context.WithCancel(context.Background())
				counted := &countedContext{Context: base, cancel: release, stop: stop}
				fail(counted, t, ts, r, track, context.Canceled)
				release()
				if counted.calls != stop {
					t.Fatalf("cancellation poll=%d want=%d", counted.calls, stop)
				}
			}
			base, release := context.WithCancel(context.Background())
			defer release()
			counted := &countedContext{Context: base, cancel: release, stop: tc.polls + 1}
			got, err := cvd.Compute(counted, ts, r, track)
			if err != nil || counted.calls != tc.polls {
				t.Fatalf("success polls=%d want=%d error=%v", counted.calls, tc.polls, err)
			}
			equal(t, got, run(t, ts, r))
		})
	}
}

// TestCVD_Ownership checks independent channels, calls and input preservation.
// Mutations after successful publication must not leak across results.
func TestCVD_Ownership(t *testing.T) {
	ts, r := fixture(100, 20)
	tc, rc := slices.Clone(ts), slices.Clone(r)
	a, b := run(t, ts, r), run(t, ts, r)
	// Mutate each caller-owned channel separately; another same-type channel must not alias it.
	a.Delta[0] = 99
	if a.Cumulative[0] != b.Cumulative[0] {
		t.Fatal("Delta aliases Cumulative")
	}
	a.Cumulative[0] = 98
	if a.Delta[0] != 99 {
		t.Fatal("Cumulative aliases Delta")
	}
	a.UnknownVolume[0] = 97
	a.Valid[0] = false
	// The first fixture record is Unknown, so Complete[0] is false initially.
	a.Complete[1] = true
	if !a.Valid[1] {
		t.Fatal("Complete aliases Valid")
	}
	a.Valid[1] = false
	if !a.Complete[1] {
		t.Fatal("Valid aliases Complete")
	}
	equal(t, b, run(t, ts, r))
	// Caller input mutation after return must not alter the previously returned artifact.
	ts[0].Volume++
	r[1] = true
	equal(t, b, run(t, tc, rc))
	ts[0], r[1] = tc[0], rc[1]
	if !slices.Equal(ts, tc) || !slices.Equal(r, rc) {
		t.Fatal("mutation")
	}
	ts[99].Side = 9
	tc = slices.Clone(ts)
	fail(context.Background(), t, ts, r, track, cvd.ErrSide)
	if !slices.Equal(ts, tc) || !slices.Equal(r, rc) {
		t.Fatal("mutation on error")
	}
}

// TestCVD_Concurrent checks full result parity and independent ownership under race.
// Workers publish their outcomes; assertions execute in the owning test goroutine.
func TestCVD_Concurrent(t *testing.T) {
	ts, r := fixture(2048, 128)
	want := run(t, ts, r)
	const workers = 8
	type outcome struct {
		result *cvd.Result
		err    error
	}
	results := make(chan outcome, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			v, e := cvd.Compute(context.Background(), ts, r, track)
			results <- outcome{v, e}
		}()
	}
	wg.Wait()
	close(results)
	for item := range results {
		if item.err != nil {
			t.Fatal(item.err)
		}
		equal(t, item.result, want)
		item.result.Delta[0] = 99 // A later independently computed result must not share storage.
	}
}
