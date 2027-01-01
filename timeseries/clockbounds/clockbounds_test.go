// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds_test defends the exact public clock evidence contract.
// All numerical, cancellation and causality assertions go through Estimate.
package clockbounds_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/timeseries/clockbounds"
)

// TestEstimateAdmission exercises each call-level failure and its precedence.
// Invalid data never obscures cancellation, policy or resource admission.
func TestEstimateAdmission(t *testing.T) {
	ctx := context.Background()
	valid := clockbounds.Options{AtNS: 200, MaxAgeNS: 200, MaxRTTNS: 100, MinProbes: 1}
	oversize := make([]clockbounds.Probe, clockbounds.MaxProbes+1)
	var nilCtx context.Context
	got, err := clockbounds.Estimate(nilCtx, oversize, clockbounds.Options{})
	mustErrorIs(t, err, clockbounds.ErrNilContext)
	mustNilState(t, got, true, "nil context")

	// A distinct cancellation reason and the standard error must both survive.
	cause := errors.New("source epoch closed")
	canceled, cancel := context.WithCancelCause(ctx)
	cancel(cause)
	got, err = clockbounds.Estimate(canceled, oversize, clockbounds.Options{})
	mustErrorIs(t, err, context.Canceled)
	mustErrorIs(t, err, cause)
	mustNilState(t, got, true, "canceled before options")

	// The fixed historical deadline cannot introduce timing-sensitive assertions.
	deadline, release := context.WithDeadline(ctx, time.Unix(0, 0))
	defer release()
	got, err = clockbounds.Estimate(deadline, oversize, clockbounds.Options{})
	mustErrorIs(t, err, context.DeadlineExceeded)
	mustNilState(t, got, true, "expired deadline")

	for _, tc := range []struct {
		name   string
		change func(*clockbounds.Options)
	}{
		{"negative decision", func(o *clockbounds.Options) { o.AtNS = -1 }},
		{"negative age", func(o *clockbounds.Options) { o.MaxAgeNS = -1 }},
		{"zero RTT", func(o *clockbounds.Options) { o.MaxRTTNS = 0 }},
		{"negative RTT", func(o *clockbounds.Options) { o.MaxRTTNS = -1 }},
		{"drift at limit", func(o *clockbounds.Options) { o.DriftPPB = nsPerSecond }},
		{"drift above limit", func(o *clockbounds.Options) { o.DriftPPB = math.MaxUint32 }},
		{"zero minimum", func(o *clockbounds.Options) { o.MinProbes = 0 }},
		{"negative minimum", func(o *clockbounds.Options) { o.MinProbes = -1 }},
		{"minimum above limit", func(o *clockbounds.Options) { o.MinProbes = clockbounds.MaxProbes + 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := valid
			tc.change(&opts)
			got, err := clockbounds.Estimate(ctx, oversize, opts)
			mustErrorIs(t, err, clockbounds.ErrOptions)
			mustNilState(t, got, true, tc.name)
		})
	}
	got, err = clockbounds.Estimate(ctx, oversize, valid)
	mustErrorIs(t, err, clockbounds.ErrResource)
	mustNilState(t, got, true, "resource before probe shape")

	// Both resource and minimum limits are inclusive at their largest admitted value.
	valid.MinProbes = clockbounds.MaxProbes
	estimateWant(t, repeatedProbes(clockbounds.MaxProbes), valid, clockbounds.Result{
		Status: clockbounds.Bounded, Used: clockbounds.MaxProbes, LowerIndex: 0, UpperIndex: 0, AtNS: 200,
	})
}

// TestEstimateProbeAdmission checks every coordinate rule and the original-index precedence.
// Future rows are rejected even if no numerical contribution could survive the filters.
func TestEstimateProbeAdmission(t *testing.T) {
	opts := clockbounds.Options{AtNS: 200, MaxAgeNS: 20, MaxRTTNS: 20, MinProbes: 1}
	first := probe(7, 100, 180, 180, 160, 10)
	for _, tc := range []struct {
		name string
		rows []clockbounds.Probe
		want error
	}{
		{"negative send", []clockbounds.Probe{probe(1, -1, 2, 2, 10, 1)}, clockbounds.ErrProbe},
		{"receive before send", []clockbounds.Probe{probe(1, 3, 2, 2, 10, 1)}, clockbounds.ErrProbe},
		{"availability before receipt", []clockbounds.Probe{probe(1, 1, 3, 2, 10, 1)}, clockbounds.ErrProbe},
		{"negative stamp", []clockbounds.Probe{probe(1, 1, 2, 2, -1, 1)}, clockbounds.ErrProbe},
		{"zero quantum", []clockbounds.Probe{probe(1, 1, 2, 2, 10, 0)}, clockbounds.ErrProbe},
		{"negative quantum", []clockbounds.Probe{probe(1, 1, 2, 2, 10, -1)}, clockbounds.ErrProbe},
		{"misaligned stamp", []clockbounds.Probe{probe(1, 1, 2, 2, 11, 10)}, clockbounds.ErrProbe},
		{"shape before future and order", []clockbounds.Probe{probe(0, 1, 2, 201, 11, 10)}, clockbounds.ErrProbe},
		{"future before zero sequence", []clockbounds.Probe{probe(0, 0, 30, 201, 10, 1)}, clockbounds.ErrFuture},
		{"future despite stale and slow", []clockbounds.Probe{probe(1, 0, 30, 201, 10, 1)}, clockbounds.ErrFuture},
		{"future after accepted row", []clockbounds.Probe{first, probe(8, 190, 200, 201, 200, 1)}, clockbounds.ErrFuture},
		{"zero sequence", []clockbounds.Probe{probe(0, 0, 0, 0, 0, 1)}, clockbounds.ErrOrder},
		{"duplicate sequence", []clockbounds.Probe{first, probe(7, 180, 180, 180, 180, 1)}, clockbounds.ErrOrder},
		{"decreasing sequence", []clockbounds.Probe{first, probe(6, 180, 180, 180, 180, 1)}, clockbounds.ErrOrder},
		{"decreasing availability", []clockbounds.Probe{first, probe(8, 0, 1, 179, 10, 1)}, clockbounds.ErrOrder},
		{"first bad index wins", []clockbounds.Probe{probe(0, 0, 0, 0, 0, 1), probe(2, 0, 0, 201, 1, 0)}, clockbounds.ErrOrder},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := clockbounds.Estimate(context.Background(), tc.rows, opts)
			mustErrorIs(t, err, tc.want)
			mustNilState(t, got, true, tc.name)
		})
	}
}

// TestEstimateGoldenIntersection locks both extrema, independent ties and conflict priority.
// A later filtered probe cannot repair already contradictory accepted evidence.
func TestEstimateGoldenIntersection(t *testing.T) {
	rows := []clockbounds.Probe{probe(1, 100, 140, 140, 160, 10), probe(2, 160, 180, 180, 200, 10)}
	opts := clockbounds.Options{AtNS: 200, MaxAgeNS: 100, MaxRTTNS: 40, MinProbes: 2}
	want := clockbounds.Result{Status: clockbounds.Bounded, Used: 2, LowerNS: 20, UpperNS: 49,
		LowerIndex: 0, UpperIndex: 1, AtNS: 200}
	estimateWant(t, rows, opts, want)
	// The same nonempty interval is preserved when count policy is stricter.
	opts.MinProbes = 3
	want.Status = clockbounds.Insufficient
	estimateWant(t, rows, opts, want)
	// Shift the second stamp, then append a slow observation with a later delivery.
	rows[1].StampNS = 260
	rows = append(rows, probe(8, 100, 200, 200, 200, 10))
	want = clockbounds.Result{Status: clockbounds.Conflict, Used: 2, TooSlow: 1,
		LowerNS: 80, UpperNS: 69, LowerIndex: 1, UpperIndex: 0, AtNS: 200}
	estimateWant(t, rows, opts, want)
}

// TestEstimateFilterBoundaries distinguishes receipt age from availability and RTT.
// It also covers original-index witnesses after rejected observations.
func TestEstimateFilterBoundaries(t *testing.T) {
	opts := clockbounds.Options{AtNS: 200, MaxAgeNS: 20, MaxRTTNS: 20, MinProbes: 1}
	rows := []clockbounds.Probe{
		probe(1, 100, 160, 170, 150, 10),  // Old and slow: old alone, even if receipt-to-use is short.
		probe(4, 150, 180, 181, 170, 10),  // Age equality; RTT exceeds the limit.
		probe(7, 160, 180, 190, 200, 10),  // Both equalities admitted.
		probe(8, 159, 179, 190, 190, 10),  // Age one over, send order may reverse.
		probe(9, 159, 180, 195, 200, 10),  // RTT one over.
		probe(12, 160, 180, 200, 200, 10), // Tie on both sides, availability at decision.
	}
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Bounded, Used: 2,
		TooOld: 2, TooSlow: 2, LowerNS: 20, UpperNS: 49, LowerIndex: 2, UpperIndex: 2, AtNS: 200})
	// Availability equal to AtNS cannot rescue an old receipt.
	opts.MaxAgeNS = 0
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Insufficient,
		TooOld: len(rows), LowerIndex: -1, UpperIndex: -1, AtNS: 200})
	// With no accepted probes, both rejection counts are still published.
	opts.MaxAgeNS = 20
	estimateWant(t, rows[:2], opts, clockbounds.Result{Status: clockbounds.Insufficient,
		TooOld: 1, TooSlow: 1, LowerIndex: -1, UpperIndex: -1, AtNS: 200})
}

// TestEstimateEmptyAndNilable distinguishes absence, unclassified zero and valid empty evidence.
// It also locks the method identity and published status values.
func TestEstimateEmptyAndNilable(t *testing.T) {
	var absent *clockbounds.Result
	var typed interface{ IsNil() bool } = absent
	mustNilState(t, nil, true, "nil interface")
	mustNilState(t, typed, true, "typed nil")
	mustNilState(t, &clockbounds.Result{}, false, "allocated zero")
	mustNilState(t, 0, false, "non-nil scalar")
	mustEqualString(t, clockbounds.Method, "causal-offset-envelope-v1", "method")
	mustEqualInt(t, int(clockbounds.Insufficient), 1, "insufficient code")
	mustEqualInt(t, int(clockbounds.Conflict), 2, "conflict code")
	mustEqualInt(t, int(clockbounds.Bounded), 3, "bounded code")
	opts := clockbounds.Options{AtNS: 0, MaxAgeNS: 0, MaxRTTNS: 1, MinProbes: 1}
	want := clockbounds.Result{Status: clockbounds.Insufficient, LowerIndex: -1, UpperIndex: -1}
	for _, rows := range [][]clockbounds.Probe{nil, {}} {
		estimateWant(t, rows, opts, want)
	}
	// Timestamp zero and the largest positive sequence are not missing-value sentinels.
	estimateWant(t, []clockbounds.Probe{probe(math.MaxUint64, 0, 0, 0, 0, 1)}, opts,
		clockbounds.Result{Status: clockbounds.Bounded, Used: 1})
}

// TestEstimateDriftCeiling verifies exact, fractional and almost maximal products.
// The expected allowances are derived independently from elementary integer identities.
func TestEstimateDriftCeiling(t *testing.T) {
	for _, tc := range []struct {
		name      string
		at, stamp int64
		rate      uint32
		allowance int64
	}{
		{"one nanosecond at one ppb", 101, 100, 1, 1},
		{"zero drift", 101, 100, 0, 0},
		{"zero duration", 100, 100, nsPerSecond - 1, 0},
		{"exact quotient", 100 + nsPerSecond, 100, 1, 1},
		{"one beyond quotient", 101 + nsPerSecond, 100, 1, 2},
		// ceil(M*(1e9-1)/1e9) = M-floor(M/1e9), without forming the product.
		{"93-bit product", math.MaxInt64, 0, nsPerSecond - 1, math.MaxInt64 - math.MaxInt64/nsPerSecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows := []clockbounds.Probe{probe(1, tc.stamp, tc.stamp, tc.stamp, tc.stamp, 1)}
			opts := clockbounds.Options{AtNS: tc.at, MaxAgeNS: math.MaxInt64, MaxRTTNS: 1,
				DriftPPB: tc.rate, MinProbes: 1}
			estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Bounded, Used: 1,
				LowerNS: -tc.allowance, UpperNS: tc.allowance, AtNS: tc.at})
		})
	}
	// Drift duration begins at send, not receipt or publication. Age uses receipt only.
	estimateWant(t, []clockbounds.Probe{probe(1, 0, nsPerSecond, nsPerSecond+3, nsPerSecond, 1)},
		clockbounds.Options{AtNS: nsPerSecond + 3, MaxAgeNS: 3, MaxRTTNS: nsPerSecond, DriftPPB: 1, MinProbes: 1},
		clockbounds.Result{Status: clockbounds.Bounded, Used: 1, LowerNS: -2,
			UpperNS: nsPerSecond + 2, AtNS: nsPerSecond + 3})
}

// TestEstimateWidePublication separates intermediate width from public representability.
// Both overflow directions, exact int64 limits and late range rescue are tested.
func TestEstimateWidePublication(t *testing.T) {
	const m = int64(math.MaxInt64)
	upperWide := probe(1, 0, 0, 0, m, m) // U=2*M-1, but L=M.
	upperTight := probe(2, 0, 0, 0, m, 1)
	opts := clockbounds.Options{AtNS: 0, MaxAgeNS: 0, MaxRTTNS: 1, MinProbes: 1}
	got, err := clockbounds.Estimate(context.Background(), []clockbounds.Probe{upperWide}, opts)
	mustErrorIs(t, err, clockbounds.ErrRange)
	mustNilState(t, got, true, "upper range")
	estimateWant(t, []clockbounds.Probe{upperWide, upperTight}, opts, clockbounds.Result{
		Status: clockbounds.Bounded, Used: 2, LowerNS: m, UpperNS: m, LowerIndex: 0, UpperIndex: 1})

	// Stamp+Quantum can itself exceed int64 even though subtracting send rescues U.
	opts = clockbounds.Options{AtNS: m, MaxAgeNS: m, MaxRTTNS: m, MinProbes: 1}
	estimateWant(t, []clockbounds.Probe{probe(1, m, m, m, m, m)}, opts, clockbounds.Result{
		Status: clockbounds.Bounded, Used: 1, UpperNS: m - 1, AtNS: m})
	opts.DriftPPB = 1
	lowerWide := probe(1, 0, m, m, 0, 1) // L < MinInt64.
	lowerTight := probe(2, m, m, m, m, 1)
	got, err = clockbounds.Estimate(context.Background(), []clockbounds.Probe{lowerWide}, opts)
	mustErrorIs(t, err, clockbounds.ErrRange)
	mustNilState(t, got, true, "lower range")
	estimateWant(t, []clockbounds.Probe{lowerWide, lowerTight}, opts, clockbounds.Result{
		Status: clockbounds.Bounded, Used: 2, LowerIndex: 1, UpperIndex: 1, AtNS: m})
	estimateWant(t, []clockbounds.Probe{probe(1, m-1, m, m, 0, 1)}, opts, clockbounds.Result{
		Status: clockbounds.Bounded, Used: 1, LowerNS: math.MinInt64, UpperNS: -m + 2, AtNS: m})

	// Even if the first row alone would overflow, the later malformed row outranks range.
	opts = clockbounds.Options{AtNS: 0, MaxAgeNS: 0, MaxRTTNS: 1, MinProbes: 1}
	got, err = clockbounds.Estimate(context.Background(), []clockbounds.Probe{upperWide, probe(2, 0, 0, 0, 1, 0)}, opts)
	mustErrorIs(t, err, clockbounds.ErrProbe)
	mustNilState(t, got, true, "validation before range")
	// A later conflicting row still participates in extrema selection; no early exit.
	rows := []clockbounds.Probe{probe(1, 0, 0, 0, 0, 1), probe(2, 0, 0, 0, 10, 1), probe(3, 0, 0, 0, m, 1)}
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Conflict, Used: 3,
		LowerNS: m, UpperNS: 0, LowerIndex: 2, UpperIndex: 0})
}

// TestEstimateCausalPrefix proves invariance only for the unchanged available prefix.
// The full slice is explicitly rejected before and after changing a future stamp.
func TestEstimateCausalPrefix(t *testing.T) {
	rows := []clockbounds.Probe{probe(1, 100, 140, 140, 160, 10), probe(2, 160, 180, 180, 200, 10),
		probe(3, 190, 200, 201, 250, 10)}
	opts := clockbounds.Options{AtNS: 200, MaxAgeNS: 100, MaxRTTNS: 40, MinProbes: 2}
	first, err := clockbounds.Estimate(context.Background(), rows[:2], opts)
	want := clockbounds.Result{Status: clockbounds.Bounded, Used: 2, LowerNS: 20, UpperNS: 49,
		LowerIndex: 0, UpperIndex: 1, AtNS: 200}
	mustResult(t, first, err, want)
	for _, mutation := range []struct{ stamp, available int64 }{{250, 201}, {1000, 202}} {
		rows[2].StampNS = mutation.stamp
		rows[2].AvailableNS = mutation.available
		estimateWant(t, rows[:2], opts, want)
		got, err := clockbounds.Estimate(context.Background(), rows, opts)
		mustErrorIs(t, err, clockbounds.ErrFuture)
		mustNilState(t, got, true, "future suffix")
	}
	// At exact availability the complete sequence is legal, and new evidence conflicts.
	opts.AtNS = 202
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Conflict, Used: 3,
		LowerNS: 800, UpperNS: 49, LowerIndex: 2, UpperIndex: 1, AtNS: 202})
	// Mutating input and another result cannot retroactively mutate a previous artifact.
	rows[0] = clockbounds.Probe{}
	if *first != want {
		t.Fatalf("published evidence changed: %+v", first)
	}
}

// TestEstimateCancellationPolls tests both scans, even for wholly filtered inputs.
// A logical context makes every checkpoint reproducible without scheduler timing.
func TestEstimateCancellationPolls(t *testing.T) {
	rows := repeatedProbes(2*checkpointRows + 1)
	opts := clockbounds.Options{AtNS: 100, MaxAgeNS: 0, MaxRTTNS: 1, MinProbes: 1}
	// Admission, scan 0/256/512, reduction 0/256/512, final publication.
	const totalPolls = 8
	for _, allRejected := range []bool{false, true} {
		policy := opts
		if allRejected {
			policy.AtNS++
		}
		for stop := 1; stop <= totalPolls; stop++ {
			ctx := newPollContext(stop)
			got, err := clockbounds.Estimate(ctx, rows, policy)
			mustErrorIs(t, err, context.Canceled)
			mustNilState(t, got, true, "checkpoint cancellation")
			mustEqualBool(t, ctx.stopped, true, "logical cancellation triggered")
		}
		ctx := newPollContext(0)
		got, err := clockbounds.Estimate(ctx, rows, policy)
		if err != nil || got == nil {
			t.Fatalf("active context: %+v, %v", got, err)
		}
		mustEqualInt(t, ctx.calls, totalPolls, "both passes and publication polls")
	}
	// Empty input still has an admission and a final publication poll.
	ctx := newPollContext(2)
	got, err := clockbounds.Estimate(ctx, nil, opts)
	mustErrorIs(t, err, context.Canceled)
	mustNilState(t, got, true, "empty publication")
}

// TestEstimateExhaustiveOracle checks every feasible trajectory on a small exact lattice.
// It enumerates quantization widths, true stamp buckets, creation times and all path steps;
// only the forward containment law is asserted, never equality with a feasible set.
func TestEstimateExhaustiveOracle(t *testing.T) {
	const (
		at    = 4
		rate  = nsPerSecond / 2
		scale = 2
	)
	opts := clockbounds.Options{AtNS: at, MaxAgeNS: at, MaxRTTNS: at, DriftPPB: rate, MinProbes: 2}
	feasible, cases, fractional := 0, 0, 0
	for _, q0 := range []int64{1, 2} {
		for _, q1 := range []int64{1, 2} {
			for z0 := int64(0); z0 <= 6; z0 += q0 {
				for z1 := int64(0); z1 <= 6; z1 += q1 {
					rows := []clockbounds.Probe{probe(1, 0, 1, 1, z0, q0), probe(2, 2, 3, 3, z1, q1)}
					got, err := clockbounds.Estimate(context.Background(), rows, opts)
					if err != nil || got == nil {
						t.Fatalf("oracle case %v: result=%+v err=%v", rows, got, err)
					}
					cases++
					visitTrajectories(func(path [5]int64) {
						if !observedByOracle(rows[0], path) || !observedByOracle(rows[1], path) {
							return
						}
						feasible++
						if path[at]%scale != 0 {
							fractional++
						}
						if got.Status != clockbounds.Bounded || path[at] < scale*got.LowerNS || path[at] > scale*got.UpperNS {
							t.Fatalf("feasible path %v escapes %+v for %v", path, *got, rows)
						}
					})
				}
			}
		}
	}
	mustEqualInt(t, cases, 121, "observation pairs")
	// These guards prevent a vacuous oracle that never admits a physical trajectory.
	if feasible == 0 || fractional == 0 {
		t.Fatalf("vacuous oracle: feasible=%d fractional=%d", feasible, fractional)
	}
	t.Logf("oracle pairs=%d feasible witnesses=%d fractional endpoints=%d", cases, feasible, fractional)
}

// TestEstimateConcurrentReadOnly demonstrates independent workspace and result ownership.
// Worker goroutines report through a channel; only the test owner fails assertions.
func TestEstimateConcurrentReadOnly(t *testing.T) {
	const workers = 8
	rows := repeatedProbes(1024)
	opts := clockbounds.Options{AtNS: 101, MaxAgeNS: 1, MaxRTTNS: 1, DriftPPB: 1, MinProbes: 1}
	type answer struct {
		result *clockbounds.Result
		err    error
	}
	answers := make(chan answer, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := clockbounds.Estimate(context.Background(), rows, opts)
			answers <- answer{r, err}
		}()
	}
	wg.Wait()
	close(answers)
	want := clockbounds.Result{Status: clockbounds.Bounded, Used: len(rows), LowerNS: -1, UpperNS: 1, AtNS: 101}
	seen := make(map[*clockbounds.Result]bool, workers)
	for a := range answers {
		mustResult(t, a.result, a.err, want)
		if seen[a.result] {
			t.Fatal("shared result address")
		}
		seen[a.result] = true
	}
	mustEqualInt(t, len(seen), workers, "distinct result owners")
}

// TestEstimateWideRationalOracle checks the exact contract over extreme clock values.
// Every ordered triple and rate is checked against independent signed rational rounding;
// the earlier trajectory oracle separately checks the physical containment implication.
func TestEstimateWideRationalOracle(t *testing.T) {
	const m = int64(math.MaxInt64)
	templates := []clockbounds.Probe{
		probe(1, 0, 0, m, 0, 1),
		probe(1, 0, m, m, 0, 1),
		probe(1, m, m, m, m, m),
		probe(1, m-1, m, m, 0, 1),
		probe(1, 1, 1, m, m, m),
		probe(1, m-1000, m-900, m, m-1, 2),
		probe(1, 0, 1, m, 0, m),
	}
	checked, outOfRange := 0, 0
	for _, rate := range []uint32{0, 1, nsPerSecond / 2, nsPerSecond - 1} {
		opts := clockbounds.Options{AtNS: m, MaxAgeNS: m, MaxRTTNS: m, DriftPPB: rate, MinProbes: 3}
		for _, a := range templates {
			for _, b := range templates {
				for _, c := range templates {
					rows := [3]clockbounds.Probe{a, b, c}
					// Equal availability is valid; the explicit delivery keys set the order.
					rows[1].Sequence, rows[2].Sequence = 2, 3
					before := slices.Clone(rows[:])
					want, wantErr := rationalExpected(rows[:], opts)
					got, err := clockbounds.Estimate(context.Background(), rows[:], opts)
					if wantErr != nil {
						mustErrorIs(t, err, wantErr)
						mustNilState(t, got, true, "rational range")
						outOfRange++
					} else {
						mustResult(t, got, err, want)
					}
					mustProbesUnchanged(t, rows[:], before)
					checked++
				}
			}
		}
	}
	mustEqualInt(t, checked, 1372, "ordered triples across rates")
	if outOfRange == 0 || outOfRange == checked {
		t.Fatalf("vacuous range diversity: %d/%d", outOfRange, checked)
	}
	t.Logf("rational cases=%d range failures=%d", checked, outOfRange)
}

// TestEstimateOuterNotFeasibility guards the one-way nature of the theorem.
// Two simultaneous exact remote stamps require different offsets at the same instant,
// but their expanded envelopes overlap at the later decision. Bounded is correct.
func TestEstimateOuterNotFeasibility(t *testing.T) {
	rows := []clockbounds.Probe{probe(1, 0, 0, 0, 0, 1), probe(2, 0, 0, 0, 1, 1)}
	opts := clockbounds.Options{AtNS: 2, MaxAgeNS: 2, MaxRTTNS: 1, DriftPPB: nsPerSecond / 2, MinProbes: 2}
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Bounded, Used: 2, LowerNS: 0, UpperNS: 1, LowerIndex: 1, UpperIndex: 0, AtNS: 2})
}

// TestEstimateRejectedWideProbe proves that filtering does not impose a range check.
// The excluded observation is fully validated but must not affect the accepted interval.
func TestEstimateRejectedWideProbe(t *testing.T) {
	const m = int64(math.MaxInt64)
	rows := []clockbounds.Probe{probe(1, 0, 0, 0, m, m), probe(2, m, m, m, m, 1)}
	opts := clockbounds.Options{AtNS: m, MaxAgeNS: 0, MaxRTTNS: 1, DriftPPB: 0, MinProbes: 1}
	estimateWant(t, rows, opts, clockbounds.Result{Status: clockbounds.Bounded, Used: 1, TooOld: 1, LowerIndex: 1, UpperIndex: 1, AtNS: m})
}

// TestEstimateAt verifies an explicit-cutoff projection rather than a new estimator.
// The expected result and error categories are fixed independently of delegation.
func TestEstimateAt(t *testing.T) {
	ctx := context.Background()
	rows := []clockbounds.Probe{probe(1, 100, 140, 140, 160, 10), probe(2, 160, 180, 200, 200, 10)}
	before := slices.Clone(rows)
	// An obsolete cutoff in a reusable policy is replaced, not validated separately.
	policy := clockbounds.Options{AtNS: -1, MaxAgeNS: 60, MaxRTTNS: 40, MinProbes: 2}
	got, err := clockbounds.EstimateAt(ctx, rows, policy, 200)
	mustResult(t, got, err, clockbounds.Result{Status: clockbounds.Bounded, Used: 2,
		LowerNS: 20, UpperNS: 49, LowerIndex: 0, UpperIndex: 1, AtNS: 200})
	mustProbesUnchanged(t, rows, before)

	// Receipt at 180 does not make the second probe available before 200.
	got, err = clockbounds.EstimateAt(ctx, rows, policy, 199)
	mustErrorIs(t, err, clockbounds.ErrFuture)
	mustNilState(t, got, true, "no automatic prefix trimming")
	got, err = clockbounds.EstimateAt(ctx, rows[:1], policy, 199)
	mustResult(t, got, err, clockbounds.Result{Status: clockbounds.Insufficient, Used: 1,
		LowerNS: 20, UpperNS: 69, AtNS: 199})

	// Moving the cutoff by one ns changes age eligibility, not the stored policy.
	got, err = clockbounds.EstimateAt(ctx, rows, policy, 201)
	mustResult(t, got, err, clockbounds.Result{Status: clockbounds.Insufficient, Used: 1, TooOld: 1,
		LowerNS: 20, UpperNS: 49, LowerIndex: 1, UpperIndex: 1, AtNS: 201})
	got, err = clockbounds.EstimateAt(ctx, rows, policy, -1)
	mustErrorIs(t, err, clockbounds.ErrOptions)
	mustNilState(t, got, true, "negative replacement")
}

// TestEstimateAtFailureParity protects all admission categories, exact range failure,
// and the original cancellation identity when a reusable policy is projected.
func TestEstimateAtFailureParity(t *testing.T) {
	ctx := context.Background()
	const m = int64(math.MaxInt64)
	base := clockbounds.Options{AtNS: 99, MaxAgeNS: m, MaxRTTNS: m, MinProbes: 1}
	cause := errors.New("epoch retired")
	canceled, cancel := context.WithCancelCause(ctx)
	cancel(cause)
	for _, tc := range []struct {
		name string
		ctx  context.Context
		rows []clockbounds.Probe
		at   int64
		want error
	}{
		{"nil", nil, nil, -1, clockbounds.ErrNilContext},
		{"cancel", canceled, nil, -1, context.Canceled},
		{"options", ctx, nil, -1, clockbounds.ErrOptions},
		{"resource", ctx, make([]clockbounds.Probe, clockbounds.MaxProbes+1), 0, clockbounds.ErrResource},
		{"shape", ctx, []clockbounds.Probe{{}}, 0, clockbounds.ErrProbe},
		{"future", ctx, []clockbounds.Probe{probe(1, 0, 0, 1, 0, 1)}, 0, clockbounds.ErrFuture},
		{"order", ctx, []clockbounds.Probe{probe(0, 0, 0, 0, 0, 1)}, 0, clockbounds.ErrOrder},
		{"range", ctx, []clockbounds.Probe{probe(1, 0, 0, 0, m, m)}, m, clockbounds.ErrRange},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := clockbounds.EstimateAt(tc.ctx, tc.rows, base, tc.at)
			mustErrorIs(t, err, tc.want)
			mustNilState(t, got, true, tc.name)
			if tc.name == "cancel" {
				mustErrorIs(t, err, cause)
			}
		})
	}
	// The wrapper must not introduce extra context polls or skip a canonical one.
	rows := repeatedProbes(2*checkpointRows + 1)
	const polls = 8
	for stop := 1; stop <= polls; stop++ {
		logical := newPollContext(stop)
		got, err := clockbounds.EstimateAt(logical, rows, base, 100)
		mustErrorIs(t, err, context.Canceled)
		mustNilState(t, got, true, "wrapper polling")
		// context.Cause may itself call Err for custom contexts; compare the canonical path.
		canonical := newPollContext(stop)
		explicit := base
		explicit.AtNS = 100
		ref, refErr := clockbounds.Estimate(canonical, rows, explicit)
		mustErrorIs(t, refErr, context.Canceled)
		mustNilState(t, ref, true, "canonical cancellation")
		mustEqualInt(t, logical.calls, canonical.calls, "poll count parity")
	}
}

// TestEstimateAtDriftAndConflict proves that replacing the cutoff preserves the
// nonzero drift and the minimum-count/RTT policies even in contradictory evidence.
func TestEstimateAtDriftAndConflict(t *testing.T) {
	rows := []clockbounds.Probe{probe(1, 100, 100, 100, 100, 1), probe(2, 100, 100, 100, 110, 1),
		probe(3, 98, 100, 100, 100, 1)}
	policy := clockbounds.Options{MaxAgeNS: 2, MaxRTTNS: 1, DriftPPB: 1, MinProbes: 3}
	got, err := clockbounds.EstimateAt(context.Background(), rows, policy, 101)
	mustResult(t, got, err, clockbounds.Result{Status: clockbounds.Conflict, Used: 2, TooSlow: 1,
		LowerNS: 9, UpperNS: 1, LowerIndex: 1, UpperIndex: 0, AtNS: 101})
}

// TestFixtureEventAdmission exercises the caller's interval gate at equality and
// adjacent coordinates; a midpoint or a late decoder cannot rescue the event.
func TestFixtureEventAdmission(t *testing.T) {
	for _, tc := range []struct {
		name                           string
		low, high, received, available int64
		want                           bool
	}{
		{"inclusive", 90, 100, 100, 100, true},
		{"late delivery", 90, 99, 99, 101, false},
		{"partial overlap", 89, 99, 99, 100, false},
		{"possible future of receipt", 90, 100, 99, 100, false},
		{"inverted interval", 99, 90, 99, 100, false},
		{"delivery before receipt", 90, 99, 100, 99, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mustEqualBool(t, fixtureEventReady(tc.low, tc.high, tc.received, tc.available, 100, 90), tc.want, tc.name)
		})
	}
}

// TestRationalOracleEmpty ensures the reference handles absent evidence without
// synthetic zero extrema or a nil dereference; the public call must agree.
func TestRationalOracleEmpty(t *testing.T) {
	opts := clockbounds.Options{AtNS: 200, MaxAgeNS: 20, MaxRTTNS: 20, MinProbes: 1}
	want, err := rationalExpected(nil, opts)
	if err != nil || want != (clockbounds.Result{Status: clockbounds.Insufficient, LowerIndex: -1, UpperIndex: -1, AtNS: 200}) {
		t.Fatalf("invalid empty oracle result: %+v, %v", want, err)
	}
	estimateWant(t, nil, opts, want)
}

// TestEstimateWideWidthIsNotRangeError distinguishes endpoint publication from
// a caller's later width calculation. Both endpoints fit even when U-L does not.
func TestEstimateWideWidthIsNotRangeError(t *testing.T) {
	const m = int64(math.MaxInt64)
	rows := []clockbounds.Probe{probe(1, 0, m, m, 0, m)}
	opts := clockbounds.Options{MaxAgeNS: m, MaxRTTNS: m, MinProbes: 1}
	got, err := clockbounds.EstimateAt(context.Background(), rows, opts, m)
	mustResult(t, got, err, clockbounds.Result{Status: clockbounds.Bounded, Used: 1,
		LowerNS: -m, UpperNS: m - 1, AtNS: m})
}
