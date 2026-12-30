// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information_test checks exact ratios, cancellation, and result ownership.
// All assertions exercise public operations, not internal implementation symbols.
package information_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/big"
	"math/rand"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/numeric/information"
)

// TestSupport anchors support, exact zeros, canonical vectors and absence semantics.
func TestSupport(t *testing.T) {
	cases := []struct {
		a, b  []uint64
		want  float64
		index int
	}{
		{[]uint64{1, 2, 0}, []uint64{3, 6, 0}, 0, 0},
		{[]uint64{2, 0}, []uint64{0, 2}, math.Ln2, 0},
		{[]uint64{1, 1}, []uint64{1, 0}, .21576155433883565, 1},
		{[]uint64{3, 0, 1}, []uint64{3, 1, 0}, math.Ln2 / 4, 1},
	}
	for _, c := range cases {
		r := solve(t, c.a, c.b)
		closeValue(t, r.Nats, c.want)
		if r.MaxIndex != c.index {
			t.Fatal(r.MaxIndex)
		}
		checkOracle(t, c.a, c.b)
	}
	var nilResult *information.JSResult
	if !nilResult.IsNil() {
		t.Fatal("nil state")
	}
	if v, ok := nilResult.Contribution(0); ok || v != 0 || math.Signbit(v) {
		t.Fatal("nil lookup")
	}
	r := solve(t, []uint64{1, 0}, []uint64{2, 0})
	for _, i := range []int{-1, 2} {
		if v, ok := r.Contribution(i); ok || v != 0 || math.Signbit(v) {
			t.Fatal("invalid lookup")
		}
	}
	if v, ok := r.Contribution(1); !ok || v != 0 || math.Signbit(v) {
		t.Fatal("valid zero")
	}
}

// TestRareBin checks finite logarithms and tiny one-sided masses at the exact total limit.
func TestRareBin(t *testing.T) {
	m := information.MaxTotal
	checkOracle(t, []uint64{m - 1, 1}, []uint64{1, m - 1})
	checkOracle(t, []uint64{m - 1, 1, 0}, []uint64{m - 1, 0, 1})
}

// TestSymmetry compares both argument orders bit-for-bit and checks independent entropy.
func TestSymmetry(t *testing.T) {
	a, b := []uint64{4, 1, 0, 6, 100, 12}, []uint64{5, 2, 8, 4, 99, 11}
	r, s := solve(t, a, b), solve(t, b, a)
	if r.Nats != s.Nats || r.MaxIndex != s.MaxIndex {
		t.Fatal("asymmetry")
	}
	for i, v := range r.Contributions {
		if math.Float64bits(v) != math.Float64bits(s.Contributions[i]) {
			t.Fatal(i)
		}
	}
	checkOracle(t, a, b)
}

// TestScale checks independent rescaling of each histogram without changing probabilities.
func TestScale(t *testing.T) {
	a, b := []uint64{1, 5, 8}, []uint64{2, 4, 7}
	r := solve(t, a, b)
	s := solve(t, []uint64{7, 35, 56}, []uint64{22, 44, 77})
	closeValue(t, s.Nats, r.Nats)
	for i, v := range r.Contributions {
		closeValue(t, s.Contributions[i], v)
	}
}

// TestFirstMaximum anchors ties, leading zero bins and strict greater-than selection.
func TestFirstMaximum(t *testing.T) {
	r := solve(t, []uint64{0, 1, 0, 1}, []uint64{0, 0, 1, 0})
	if r.MaxIndex != 2 {
		t.Fatal(r.MaxIndex)
	}
	r = solve(t, []uint64{0, 1, 0}, []uint64{0, 0, 1})
	if r.MaxIndex != 1 {
		t.Fatal(r.MaxIndex)
	}
}

// TestBranchBoundary compares the inclusive seam and rational neighbors against entropy.
func TestBranchBoundary(t *testing.T) {
	// Adjacent integer counts at the largest legal total resolve d around 1/8.
	const half = information.MaxTotal / 2
	for _, delta := range []uint64{half/8 - 1, half / 8, half/8 + 1} {
		checkOracle(t, []uint64{half + delta, half - delta}, []uint64{half - delta, half + delta})
	}
	for _, delta := range []uint64{124999, 125000, 125001} {
		checkOracle(t, []uint64{1000000 + delta, 1000000 - delta}, []uint64{1000000 - delta, 1000000 + delta})
	}
}

// TestExactRatio exercises the 108-bit sum and a cross-product difference of one.
func TestExactRatio(t *testing.T) {
	m := information.MaxTotal
	checkOracle(t, []uint64{m}, []uint64{m})
	a, b := []uint64{m/2 - 1, m/2 - 2}, []uint64{m / 2, m/2 - 1}
	// Check the determinant independently: the mathematical difference is exactly one.
	A, B := exactTotal(t, a), exactTotal(t, b)
	x := new(big.Int).Mul(new(big.Int).SetUint64(a[0]), new(big.Int).SetUint64(B))
	y := new(big.Int).Mul(new(big.Int).SetUint64(b[0]), new(big.Int).SetUint64(A))
	if x.Sub(x, y).Cmp(big.NewInt(1)) != 0 {
		t.Fatal("fixture lost unit determinant")
	}
	r := solve(t, a, b)
	if r.Nats <= 0 {
		t.Fatal("unit cross-product difference lost")
	}
	checkOracle(t, a, b)
}

// TestErrorOrder exercises competing violations in the declared phase order.
func TestErrorOrder(t *testing.T) {
	ctx := context.Background()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	m := information.MaxTotal
	cases := []struct {
		ctx  context.Context
		a, b []uint64
		k    int
		want error
	}{
		{nil, nil, nil, 0, information.ErrNilContext}, {cancelled, nil, nil, 0, context.Canceled}, {ctx, nil, nil, 0, information.ErrShape}, {ctx, []uint64{1}, []uint64{1, 2}, 0, information.ErrShape}, {ctx, []uint64{m + 1}, []uint64{0}, 0, information.ErrBudget}, {ctx, []uint64{1, 1}, []uint64{1, 1}, 1, information.ErrBudget}, {ctx, []uint64{m, 1}, []uint64{0, 0}, 2, information.ErrExactRange}, {ctx, []uint64{0}, []uint64{math.MaxUint64}, 1, information.ErrExactRange}, {ctx, []uint64{0}, []uint64{1}, 1, information.ErrEmptyMass}, {ctx, []uint64{1}, []uint64{0}, 1, information.ErrEmptyMass}}
	for i, c := range cases {
		r, e := information.JensenShannon(c.ctx, c.a, c.b, c.k)
		if r != nil || !errors.Is(e, c.want) {
			t.Fatalf("case %d result=%v err=%v want=%v", i, r, e, c.want)
		}
	}
}

// TestCancelledScan cancels at all observable phase and scan boundaries without timers.
func TestCancelledScan(t *testing.T) {
	a, b := make([]uint64, 513), make([]uint64, 513)
	a[0], b[0] = 1, 1
	for n := 1; n <= 15; n++ {
		base, cancel := context.WithCancel(context.Background())
		ctx := &pollContext{Context: base, remaining: n, cancel: cancel}
		r, e := information.JensenShannon(ctx, a, b, len(a))
		cancel()
		if n <= 14 {
			if r != nil || !errors.Is(e, context.Canceled) {
				t.Fatalf("poll %d: %v %v", n, r, e)
			}
		} else if e != nil || r == nil {
			t.Fatalf("poll %d: %v", n, e)
		}
	}
}

// TestLargeCoarseningOwnership checks common coarsening and detached storage on 65,536 bins.
func TestLargeCoarseningOwnership(t *testing.T) {
	a, b := make([]uint64, 65536), make([]uint64, 65536)
	x, y := make([]uint64, 256), make([]uint64, 256)
	for i := range a {
		a[i] = uint64(i % 13)
		b[i] = uint64(i % 17)
		x[i/256] += a[i]
		y[i/256] += b[i]
	}
	r, s := solve(t, a, b), solve(t, x, y)
	if s.Nats > r.Nats+coarseningTolerance {
		t.Fatal("coarsening")
	}
	originalA, originalB := slices.Clone(a), slices.Clone(b)
	same := solve(t, a, b)
	if !slices.Equal(a, originalA) || !slices.Equal(b, originalB) {
		t.Fatal("inputs modified")
	}
	v := r.Contributions[0]
	a[0] = 100
	if r.Contributions[0] != v {
		t.Fatal("alias")
	}
	r.Contributions[0] = 9
	if same.Contributions[0] != v {
		t.Fatal("prior result aliases another call")
	}
	if solve(t, a, b).Contributions[0] == 9 {
		t.Fatal("retention")
	}
}

// TestConcurrent shares immutable inputs between independent calls under the race detector.
func TestConcurrent(t *testing.T) {
	a, b := []uint64{1, 2, 3}, []uint64{3, 2, 1}
	want := solve(t, a, b).Nats
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, e := information.JensenShannon(context.Background(), a, b, 3)
			if e != nil || r == nil || r.Nats != want {
				t.Error("concurrent result", e)
			}
		}()
	}
	wg.Wait()
}

// TestDiagnosticLocation proves the first offending side and original index.
// Error classification remains errors.Is; text is checked only as diagnostic UX.
func TestDiagnosticLocation(t *testing.T) {
	m := information.MaxTotal
	for _, tc := range []struct {
		name        string
		left, right []uint64
		class       error
		diagnostic  string
	}{
		{"left first", []uint64{m, 0, 1, m}, []uint64{math.MaxUint64, 0, 0, 0}, information.ErrExactRange, "left[2]: information: count precision"},
		{"right before zero", []uint64{0, 0, 0}, []uint64{1, m, 0}, information.ErrExactRange, "right[1]: information: count precision"},
		{"both empty", []uint64{0}, []uint64{0}, information.ErrEmptyMass, "left: information: zero total"},
		{"right empty", []uint64{1}, []uint64{0}, information.ErrEmptyMass, "right: information: zero total"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := information.JensenShannon(context.Background(), tc.left, tc.right, len(tc.left))
			mustNilState(t, r, true, "atomic failure")
			mustErrorIs(t, err, tc.class)
			mustEqualString(t, err.Error(), tc.diagnostic, "diagnostic")
		})
	}
}

// TestContextCauseAndDeadline checks both standard cancellation identities and
// an independent caller cause, with no wall-clock race in the test.
func TestContextCauseAndDeadline(t *testing.T) {
	ctx, cancel := context.WithCancelCause(context.Background())
	cause := errors.New("monitor stopped")
	cancel(cause)
	r, err := information.JensenShannon(ctx, nil, nil, 0)
	mustNilState(t, r, true, "canceled result")
	mustErrorIs(t, err, context.Canceled)
	mustErrorIs(t, err, cause)
	// A deadline in the past is expired before the operation begins.
	ctxDeadline, stop := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer stop()
	r, err = information.JensenShannon(ctxDeadline, []uint64{1}, []uint64{1}, 1)
	mustNilState(t, r, true, "expired result")
	mustErrorIs(t, err, context.DeadlineExceeded)
}

// TestScalarProjection confirms the convenience facade never changes arithmetic
// or error classification, and that a zero on failure cannot masquerade as success.
func TestScalarProjection(t *testing.T) {
	a, b := []uint64{4, 2, 1}, []uint64{1, 3, 7}
	full := solve(t, a, b)
	v, err := information.JensenShannonNats(context.Background(), a, b, 3)
	if err != nil || math.Float64bits(v) != math.Float64bits(full.Nats) {
		t.Fatalf("projection: %g %v", v, err)
	}
	for _, tc := range []struct {
		ctx    context.Context
		a, b   []uint64
		budget int
		class  error
	}{
		{nil, a, b, 3, information.ErrNilContext},
		{context.Background(), nil, nil, 3, information.ErrShape},
		{context.Background(), a, b, -1, information.ErrBudget},
		{context.Background(), []uint64{0}, []uint64{1}, 1, information.ErrEmptyMass},
		{context.Background(), []uint64{math.MaxUint64}, []uint64{1}, 1, information.ErrExactRange},
	} {
		v, err = information.JensenShannonNats(tc.ctx, tc.a, tc.b, tc.budget)
		mustErrorIs(t, err, tc.class)
		if math.Float64bits(v) != 0 {
			t.Fatalf("failed projection published %g", v)
		}
	}
	v, err = information.JensenShannonNats(context.Background(), []uint64{1}, []uint64{information.MaxTotal}, 1)
	if err != nil || math.Float64bits(v) != 0 {
		t.Fatalf("valid zero projection: %g %v", v, err)
	}
}

// TestNilableAndLookup proves structural nilability without a production core import.
// A zero-valued result is non-nil, but has no existing coordinates.
func TestNilableAndLookup(t *testing.T) {
	var r *information.JSResult
	var nilable interface{ IsNil() bool } = r
	mustNilState(t, nilable, true, "typed nil")
	zero := &information.JSResult{}
	mustNilState(t, zero, false, "zero artifact")
	v, ok := zero.Contribution(0)
	if ok || math.Float64bits(v) != 0 {
		t.Fatal("zero artifact has a fabricated bin")
	}
	full := solve(t, []uint64{1, 0}, []uint64{0, 2})
	v, ok = full.Contribution(0)
	if !ok || v != math.Ln2/2 {
		t.Fatalf("valid contribution=%g %t", v, ok)
	}
	full.Contributions[0] = 0
	if v != math.Ln2/2 {
		t.Fatal("scalar lookup aliases storage")
	}
}

// TestNeumaierAdversary places many small disjoint masses after two large ones.
// The analytical divergence is ln(2); a simple left fold loses low-order bits.
func TestNeumaierAdversary(t *testing.T) {
	const n = 8192
	m := information.MaxTotal
	a, b := make([]uint64, n+2), make([]uint64, n+2)
	a[0], b[1] = m-n/2, m-n/2
	for i := 2; i < len(a); i++ {
		if i%2 == 0 {
			a[i] = 1
		} else {
			b[i] = 1
		}
	}
	r := solve(t, a, b)
	// Two ulps at ln(2) cover the rounding of positive individual terms.
	ulp := math.Nextafter(math.Ln2, math.Inf(1)) - math.Ln2
	if math.Abs(r.Nats-math.Ln2) > 2*ulp {
		t.Fatalf("compensated=%0.17g", r.Nats)
	}
	var naive float64
	for _, c := range r.Contributions {
		naive += c
	}
	if math.Abs(naive-math.Ln2) <= 2*ulp {
		t.Fatalf("fixture fails to distinguish naive=%0.17g", naive)
	}
}

// TestWideRatioOracleGrid uses a fixed random seed and bounded exact counts to
// stress carries, borrows, skewed supports, both ordering directions and scales.
func TestWideRatioOracleGrid(t *testing.T) {
	rng := rand.New(rand.NewSource(20261229))
	for trial := 0; trial < 48; trial++ {
		a, b := make([]uint64, 5), make([]uint64, 5)
		for i := range a {
			a[i] = uint64(rng.Int63n(1 << 49))
			b[i] = uint64(rng.Int63n(1 << 49))
			if (trial+i)%7 == 0 {
				a[i] = 0
			}
			if (trial+2*i)%11 == 0 {
				b[i] = 0
			}
		}
		checkOracle(t, a, b)
		x, y := solve(t, a, b), solve(t, b, a)
		if math.Float64bits(x.Nats) != math.Float64bits(y.Nats) || x.MaxIndex != y.MaxIndex {
			t.Fatalf("asymmetry trial %d", trial)
		}
		for i, v := range x.Contributions {
			if math.Float64bits(v) != math.Float64bits(y.Contributions[i]) {
				t.Fatalf("trial=%d bin=%d", trial, i)
			}
		}
	}
}

// FuzzJensenShannonAdmission exercises bounded arbitrary shapes and counts.
// The independent small-count sums decide shape, budget and empty-mass admission;
// successful calls must obey symmetry, exact totals and the numeric interval.
func FuzzJensenShannonAdmission(f *testing.F) {
	f.Add([]byte{1, 2, 0}, []byte{3, 6, 0}, 3)
	f.Add([]byte{}, []byte{}, 0)
	f.Add([]byte{0}, []byte{1}, 1)
	f.Add([]byte{1, 0}, []byte{0, 1}, 2)
	f.Fuzz(func(t *testing.T, x, y []byte, budget int) {
		if len(x) > 128 || len(y) > 128 {
			t.Skip()
		}
		a, b := make([]uint64, len(x)), make([]uint64, len(y))
		var A, B uint64
		for i, v := range x {
			a[i] = uint64(v)
			A += a[i]
		}
		for i, v := range y {
			b[i] = uint64(v)
			B += b[i]
		}
		var want error
		switch {
		case len(a) == 0 || len(a) != len(b):
			want = information.ErrShape
		case budget <= 0 || len(a) > budget:
			want = information.ErrBudget
		case A == 0 || B == 0:
			want = information.ErrEmptyMass
		}
		r, err := information.JensenShannon(context.Background(), a, b, budget)
		if want != nil {
			mustErrorIs(t, err, want)
			mustNilState(t, r, true, "fuzz admission")
			return
		}
		if err != nil || r == nil {
			t.Fatalf("admitted shape: %v", err)
		}
		if r.LeftTotal != A || r.RightTotal != B || len(r.Contributions) != len(a) || math.IsNaN(r.Nats) || r.Nats < 0 || r.Nats > math.Ln2+64*0x1p-52 {
			t.Fatal("invalid result")
		}
		s, err := information.JensenShannon(context.Background(), b, a, budget)
		if err != nil || s == nil || math.Float64bits(r.Nats) != math.Float64bits(s.Nats) || r.MaxIndex != s.MaxIndex {
			t.Fatal("asymmetry")
		}
		for i, v := range r.Contributions {
			if math.Float64bits(v) != math.Float64bits(s.Contributions[i]) || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
				t.Fatalf("invalid contribution %d", i)
			}
		}
	})
}

// TestMaxContribution tests the presence protocol and first-maximum projection.
// A corrupted exported coordinate must not cause an out-of-bounds access.
func TestMaxContribution(t *testing.T) {
	var absent *information.JSResult
	for _, r := range []*information.JSResult{absent, {}, {MaxIndex: -1, Contributions: []float64{1}}, {MaxIndex: 1, Contributions: []float64{1}}} {
		// Invalid coordinates and nil artifacts share a documented absent tuple.
		i, v, ok := r.MaxContribution()
		if i != -1 || math.Float64bits(v) != 0 || ok {
			t.Fatalf("absent maximum: %d %g %t", i, v, ok)
		}
	}
	for _, tc := range []struct {
		a, b  []uint64
		index int
		want  float64
	}{
		{[]uint64{1, 2, 0}, []uint64{3, 6, 0}, 0, 0},
		{[]uint64{0, 1, 0}, []uint64{0, 0, 1}, 1, math.Ln2 / 2},
		{[]uint64{1, 1}, []uint64{1, 0}, 1, math.Ln2 / 4},
	} {
		r := solve(t, tc.a, tc.b)
		i, v, ok := r.MaxContribution()
		mustEqualBool(t, ok, true, "present maximum")
		mustEqualInt(t, i, tc.index, "maximum index")
		closeValue(t, v, tc.want)
		// The helper reads the recorded coordinate, not a second numerical kernel.
		r.Contributions = r.Contributions[:0]
		i, v, ok = r.MaxContribution()
		if i != -1 || math.Float64bits(v) != 0 || ok {
			t.Fatal("shortened trace fabricated a maximum")
		}
	}
}

// TestDictionaryPermutation distinguishes a common reordering from semantic mismatch.
// The reduction can round differently, but mapped contributions must remain bit-identical.
func TestDictionaryPermutation(t *testing.T) {
	a, b := []uint64{10, 20, 30, 40}, []uint64{25, 50, 75, 100}
	// Proportional histograms give positive zero even when totals differ.
	r := solve(t, a, b)
	closeValue(t, r.Nats, 0)
	// An accidental one-sided dictionary change cannot be recognized from counts.
	misaligned := solve(t, a, []uint64{100, 50, 75, 25})
	if misaligned.Nats <= 0 {
		t.Fatal("one-sided permutation lost its numerical effect")
	}
	checkOracle(t, a, []uint64{100, 50, 75, 25})
	// Common permutation retains per-coordinate mathematics, not original index identity.
	x, y := []uint64{1, 7, 2, 0, 8}, []uint64{3, 0, 7, 9, 8}
	order := []int{4, 2, 0, 3, 1}
	u, v := make([]uint64, len(x)), make([]uint64, len(y))
	for i, j := range order {
		u[i], v[i] = x[j], y[j]
	}
	original, permuted := solve(t, x, y), solve(t, u, v)
	closeValue(t, permuted.Nats, original.Nats)
	for i, j := range order {
		if math.Float64bits(permuted.Contributions[i]) != math.Float64bits(original.Contributions[j]) {
			t.Fatalf("mapped contribution %d -> %d changed", j, i)
		}
	}
	checkOracle(t, u, v)
}

// TestExactRangeBoundary exhausts small boundary combinations around the exact mass cap.
// Independent arbitrary-width admission avoids reproducing the production subtraction guard.
func TestExactRangeBoundary(t *testing.T) {
	m := information.MaxTotal
	for _, a := range [][]uint64{{m, 0}, {m - 1, 1}, {m - 1, 2}, {m, 1}, {math.MaxUint64, 1}, {0, 0}} {
		for _, b := range [][]uint64{{m, 0}, {m - 1, 1}, {m, 1}, {0, 0}} {
			checkWideAdmission(t, a, b, 2)
		}
	}
}

// FuzzJensenShannonWideCounts explores full-width counts rather than byte-sized masses.
// Legal histograms, single-count overflow, overflow after accumulation, and malformed
// shapes use an independent arbitrary-integer oracle for admission and exact equality.
func FuzzJensenShannonWideCounts(f *testing.F) {
	for _, a := range [][]uint64{{1, 2}, {information.MaxTotal, 0}, {information.MaxTotal, 1}, {math.MaxUint64, 1}, {0, 0}} {
		left := make([]byte, 16)
		binary.LittleEndian.PutUint64(left, a[0])
		binary.LittleEndian.PutUint64(left[8:], a[1])
		right := make([]byte, 16)
		binary.LittleEndian.PutUint64(right, 1)
		f.Add(left, right, 2, false)
		f.Add(left, right, 2, true)
	}
	f.Fuzz(func(t *testing.T, left, right []byte, budget int, bounded bool) {
		const countBytes = 8
		const maxInputBytes = 128
		if len(left) > maxInputBytes || len(right) > maxInputBytes {
			t.Skip() // Keep fuzz work bounded independently of the generated budget.
		}
		decode := func(raw []byte) []uint64 {
			counts := make([]uint64, len(raw)/countBytes)
			for i := range counts {
				counts[i] = binary.LittleEndian.Uint64(raw[i*countBytes:])
				if bounded {
					// Reserve headroom so legal wide products are exercised frequently.
					counts[i] %= information.MaxTotal / (maxInputBytes / countBytes)
				}
			}
			return counts
		}
		checkWideAdmission(t, decode(left), decode(right), budget)
	})
}
