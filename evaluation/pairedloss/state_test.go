// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File state_test.go verifies atomic state transitions and independent PLL1 encodings.
package pairedloss_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/pairedloss"
)

func TestAccumulatorNilAndAtomicErrors(t *testing.T) {
	var nilAcc *pairedloss.Accumulator
	mustErrorIs(t, nilAcc.Add(allValid(0, 0, 0)), pairedloss.ErrInput)
	mustErrorIs(t, nilAcc.Merge(&pairedloss.Accumulator{}), pairedloss.ErrInput)
	s, err := nilAcc.Summary()
	mustErrorIs(t, err, pairedloss.ErrInput)
	mustSummary(t, s, pairedloss.Summary{})
	b, err := nilAcc.MarshalBinary()
	mustErrorIs(t, err, pairedloss.ErrInput)
	if b != nil {
		t.Fatal("nil marshal returned bytes")
	}
	mustErrorIs(t, nilAcc.UnmarshalBinary(nil), pairedloss.ErrInput)
	a := fold(t, []pairedloss.Row{allValid(1, .5, 0)})
	before := snapshot(t, &a)
	for _, r := range []pairedloss.Row{
		allValid(math.NaN(), math.Inf(1), math.Inf(-1)),
		{ActualValid: false, ModelValid: true, Model: math.Inf(1)},
		{BaselineValid: true, Baseline: math.Inf(-1)},
	} {
		mustErrorIs(t, a.Add(r), pairedloss.ErrValue)
		mustState(t, &a, before)
	}
	mustErrorIs(t, a.Merge(nil), pairedloss.ErrInput)
	mustState(t, &a, before)
	mustErrorIs(t, a.Merge(&a), pairedloss.ErrInput)
	mustState(t, &a, before)
	var empty pairedloss.Accumulator
	mustOK(t, a.Merge(&empty))
	mustState(t, &a, before)
	// Rejected operations must not change future continuation.
	next := allValid(-2, -1, 0)
	mustOK(t, a.Add(next))
	expected := fold(t, []pairedloss.Row{allValid(1, .5, 0), next})
	mustState(t, &a, snapshot(t, &expected))
}

func TestPLL1GoldenAndOwnership(t *testing.T) {
	var a pairedloss.Accumulator
	zero := make([]byte, pllSize)
	copy(zero, pllMagic)
	mustState(t, &a, zero)
	first := snapshot(t, &a)
	first[0] = 0
	mustState(t, &a, zero)
	r := allValid(0, math.SmallestNonzeroFloat64, 2*math.SmallestNonzeroFloat64)
	mustOK(t, a.Add(r))
	want := makeFrame([5]uint64{1, 1, 1, 1, 1}, big.NewInt(1), big.NewInt(2))
	mustState(t, &a, want)
	var restored pairedloss.Accumulator
	mustOK(t, restored.UnmarshalBinary(want))
	want[pllSize-1] = 99
	mustState(t, &restored, snapshot(t, &a))
	mustOK(t, restored.UnmarshalBinary(zero))
	mustState(t, &restored, zero)
	s, err := restored.Summary()
	mustOK(t, err)
	mustSummary(t, s, pairedloss.Summary{})
}

func TestPLL1SplitMergeReplay(t *testing.T) {
	maxF := math.MaxFloat64
	rows := []pairedloss.Row{allValid(-maxF, maxF, maxF), allValid(0, 1, 2), {Actual: math.NaN(), ModelValid: true}, allValid(0, math.SmallestNonzeroFloat64, 0), allValid(-1, -2, -3), {ActualValid: true, Actual: 0}, allValid(0, math.Ldexp(1, 54), math.Ldexp(1, 54)), allValid(0, 1, 3)}
	full := fold(t, rows)
	want := snapshot(t, &full)
	s, err := full.Summary()
	mustOK(t, err)
	for i := 0; i <= len(rows); i++ {
		left, right := fold(t, rows[:i]), fold(t, rows[i:])
		beforeRight := snapshot(t, &right)
		// Every split resumes from the checkpoint twice and preserves the source buffer.
		prefix := snapshot(t, &left)
		var restored pairedloss.Accumulator
		for repeat := 0; repeat < 2; repeat++ {
			mustOK(t, restored.UnmarshalBinary(prefix))
			for _, r := range rows[i:] {
				mustOK(t, restored.Add(r))
			}
			mustState(t, &restored, want)
		}
		a, b := left, right
		mustOK(t, a.Merge(&right))
		mustOK(t, b.Merge(&left))
		mustState(t, &a, want)
		mustState(t, &b, want)
		mustState(t, &right, beforeRight)
		got, err := a.Summary()
		mustOK(t, err)
		mustSummary(t, got, s)
		for j := i; j <= len(rows); j++ {
			x, y, z := fold(t, rows[:i]), fold(t, rows[i:j]), fold(t, rows[j:])
			u, v := x, y
			mustOK(t, u.Merge(&y))
			mustOK(t, u.Merge(&z))
			mustOK(t, v.Merge(&z))
			mustOK(t, x.Merge(&v))
			mustState(t, &u, want)
			mustState(t, &x, want)
		}
	}
	// Reverse order yields identical bytes, not just close summaries.
	var reverse pairedloss.Accumulator
	for i := len(rows) - 1; i >= 0; i-- {
		mustOK(t, reverse.Add(rows[i]))
	}
	mustState(t, &reverse, want)
}

func TestPLL1CorruptionAtomicity(t *testing.T) {
	a := fold(t, []pairedloss.Row{allValid(0, 1, 2)})
	before := snapshot(t, &a)
	zero := makeFrame([5]uint64{}, new(big.Int), new(big.Int))
	valid := makeFrame([5]uint64{1, 1, 1, 1, 1}, big.NewInt(1), big.NewInt(1))
	for n := 0; n < len(valid); n++ {
		mustErrorIs(t, a.UnmarshalBinary(valid[:n]), pairedloss.ErrState)
		mustState(t, &a, before)
	}
	mustErrorIs(t, a.UnmarshalBinary(append(bytes.Clone(valid), 0)), pairedloss.ErrState)
	mustState(t, &a, before)
	for i := 0; i < len(pllMagic); i++ {
		bad := bytes.Clone(valid)
		bad[i] ^= 1
		mustErrorIs(t, a.UnmarshalBinary(bad), pairedloss.ErrState)
		mustState(t, &a, before)
	}
	// Every marginal has a lower and upper constraint; test independently.
	for _, counts := range [][5]uint64{{0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {1, 0, 1, 1, 1}, {1, 1, 0, 1, 1}, {1, 1, 1, 0, 1}, {1, 1, 1, 1, 0}, {math.MaxUint64, math.MaxUint64, math.MaxUint64, math.MaxUint64, math.MaxUint64 - 1}} {
		bad := makeFrame(counts, new(big.Int), new(big.Int))
		mustErrorIs(t, a.UnmarshalBinary(bad), pairedloss.ErrState)
		mustState(t, &a, before)
	}
	// Reject each high padding bit of both sides, as well as P=0 with any loss.
	for _, offset := range []int{pllModelOffset, pllBaseOffset} {
		for bit := 3; bit < 8; bit++ {
			bad := bytes.Clone(valid)
			bad[offset] |= 1 << bit
			mustErrorIs(t, a.UnmarshalBinary(bad), pairedloss.ErrState)
			mustState(t, &a, before)
		}
		bad := bytes.Clone(zero)
		bad[offset+pllSumBytes-1] = 1
		mustErrorIs(t, a.UnmarshalBinary(bad), pairedloss.ErrState)
		mustState(t, &a, before)
	}
	limit := maxLossUnits()
	over := new(big.Int).Add(limit, big.NewInt(1))
	for _, bad := range [][]byte{makeFrame([5]uint64{1, 1, 1, 1, 1}, over, new(big.Int)), makeFrame([5]uint64{1, 1, 1, 1, 1}, new(big.Int), over)} {
		mustErrorIs(t, a.UnmarshalBinary(bad), pairedloss.ErrState)
		mustState(t, &a, before)
	}
	// An in-bound mutation is not corruption detectable by PLL1 itself.
	changed := bytes.Clone(valid)
	changed[pllSize-1] = 2
	mustOK(t, a.UnmarshalBinary(changed))
	mustState(t, &a, changed)
}

func TestPLL1MaximumCountsAndExactUpperBound(t *testing.T) {
	maxF := uint64(math.MaxUint64)
	lim := maxLossUnits()
	bound := new(big.Int).Mul(lim, new(big.Int).SetUint64(maxF))
	if bound.BitLen() != 2163 {
		t.Fatalf("bit bound=%d", bound.BitLen())
	}
	counts := [5]uint64{maxF, maxF, maxF, maxF, maxF}
	var a pairedloss.Accumulator
	full := makeFrame(counts, bound, bound)
	mustOK(t, a.UnmarshalBinary(full))
	mustState(t, &a, full)
	// Max count is valid even when its mean is not publishable.
	s, err := a.Summary()
	mustErrorIs(t, err, pairedloss.ErrRange)
	mustSummary(t, s, pairedloss.Summary{})
	mustErrorIs(t, a.Add(allValid(0, 0, 0)), pairedloss.ErrRange)
	mustState(t, &a, full)
	mustErrorIs(t, a.Add(allValid(math.NaN(), 0, 0)), pairedloss.ErrValue)
	mustState(t, &a, full)
	other := fold(t, []pairedloss.Row{allValid(0, 0, 0)})
	otherBefore := snapshot(t, &other)
	mustErrorIs(t, a.Merge(&other), pairedloss.ErrRange)
	mustState(t, &a, full)
	mustState(t, &other, otherBefore)
	mustErrorIs(t, other.Merge(&a), pairedloss.ErrRange)
	mustState(t, &other, otherBefore)
	mustState(t, &a, full)
	var empty pairedloss.Accumulator
	mustOK(t, a.Merge(&empty))
	mustState(t, &a, full)
	// Exactly one row of headroom admits the worst-case loss and fills every count.
	prev := maxF - 1
	prevBound := new(big.Int).Mul(lim, new(big.Int).SetUint64(prev))
	prefix := makeFrame([5]uint64{prev, prev, prev, prev, prev}, prevBound, prevBound)
	mustOK(t, a.UnmarshalBinary(prefix))
	mustOK(t, a.Add(allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64)))
	mustState(t, &a, full)
	mustOK(t, a.UnmarshalBinary(prefix))
	last := fold(t, []pairedloss.Row{allValid(-math.MaxFloat64, math.MaxFloat64, math.MaxFloat64)})
	mustOK(t, a.Merge(&last))
	mustState(t, &a, full)
	over := new(big.Int).Add(bound, big.NewInt(1))
	mustErrorIs(t, a.UnmarshalBinary(makeFrame(counts, over, bound)), pairedloss.ErrState)
	mustState(t, &a, full)
	// Check coverage for uint64 counts without rounding numerator and denominator separately.
	c := [5]uint64{maxF, maxF, maxF / 2, maxF, maxF / 2}
	zero := new(big.Int)
	mustOK(t, a.UnmarshalBinary(makeFrame(c, zero, zero)))
	s, err = a.Summary()
	mustOK(t, err)
	mustFloat(t, s.Coverage, ratRound(ratio(c[4], c[1])), "large exact coverage")
	// A feasible marginal state whose naive A+M+B and 2*S+P overflow.
	c = [5]uint64{maxF, maxF, maxF, maxF - 1, maxF - 1}
	mustOK(t, a.UnmarshalBinary(makeFrame(c, zero, zero)))
	c = [5]uint64{maxF, maxF, maxF, 0, 0}
	mustOK(t, a.UnmarshalBinary(makeFrame(c, zero, zero)))
	// Nonzero remainder with large divisor near half, with numerator spanning words.
	for _, n := range []*big.Int{big.NewInt(1), new(big.Int).SetUint64(maxF / 2), new(big.Int).SetUint64(maxF/2 + 1), new(big.Int).SetUint64(maxF)} {
		frame := makeFrame(counts, n, new(big.Int))
		mustOK(t, a.UnmarshalBinary(frame))
		s, err = a.Summary()
		mustOK(t, err)
		mustFloat(t, s.ModelMAE, floatOracleRound(n, maxF, -dyadicScale), "large divisor rounding")
	}
}

func TestPLL1AllSmallMarginals(t *testing.T) {
	// Enumerate all achievable counts for 0..4 rows by independent 8-mask generation.
	const maxRows = 4
	reachable := map[[5]uint64]bool{{}: true}
	frontier := [][5]uint64{{}}
	for step := 0; step < maxRows; step++ {
		next := make([][5]uint64, 0, len(frontier)*8)
		for _, c := range frontier {
			for mask := 0; mask < 8; mask++ {
				d := c
				d[0]++
				if mask&1 != 0 {
					d[1]++
				}
				if mask&2 != 0 {
					d[2]++
				}
				if mask&4 != 0 {
					d[3]++
				}
				if mask == 7 {
					d[4]++
				}
				if !reachable[d] {
					reachable[d] = true
					next = append(next, d)
				}
			}
		}
		frontier = next
	}
	var a pairedloss.Accumulator
	zero := new(big.Int)
	for s := uint64(0); s <= maxRows; s++ {
		for x := uint64(0); x <= s+1; x++ {
			for y := uint64(0); y <= s+1; y++ {
				for z := uint64(0); z <= s+1; z++ {
					for p := uint64(0); p <= s+1; p++ {
						c := [5]uint64{s, x, y, z, p}
						frame := makeFrame(c, zero, zero)
						err := a.UnmarshalBinary(frame)
						if reachable[c] {
							mustOK(t, err)
							mustState(t, &a, frame)
						} else {
							mustErrorIs(t, err, pairedloss.ErrState)
						}
					}
				}
			}
		}
	}
}

func FuzzPLL1Admission(f *testing.F) {
	zero := make([]byte, pllSize)
	copy(zero, pllMagic)
	f.Add(zero)
	valid := bytes.Clone(zero)
	for i := 0; i < 5; i++ {
		setCount(valid, i, 1)
	}
	valid[pllSize-1] = 1
	f.Add(valid)
	f.Fuzz(func(t *testing.T, data []byte) {
		a := fold(t, []pairedloss.Row{allValid(1, .5, 0)})
		before := snapshot(t, &a)
		// Independent admission via unbounded counts and sum arithmetic.
		ok := len(data) == pllSize && string(data[:len(pllMagic)]) == pllMagic
		if ok {
			var c [5]uint64
			for i := range c {
				c[i] = binary.BigEndian.Uint64(data[pllCountOffset+i*pllCountBytes:])
			}
			s, p := c[0], c[4]
			ok = p <= c[1] && p <= c[2] && p <= c[3] && c[1] <= s && c[2] <= s && c[3] <= s
			left := new(big.Int).SetUint64(c[1])
			left.Add(left, new(big.Int).SetUint64(c[2]))
			left.Add(left, new(big.Int).SetUint64(c[3]))
			right := new(big.Int).Lsh(new(big.Int).SetUint64(s), 1)
			right.Add(right, new(big.Int).SetUint64(p))
			ok = ok && left.Cmp(right) <= 0
			bound := new(big.Int).Mul(maxLossUnits(), new(big.Int).SetUint64(p))
			m := new(big.Int).SetBytes(data[pllModelOffset:pllBaseOffset])
			b := new(big.Int).SetBytes(data[pllBaseOffset:])
			ok = ok && m.Cmp(bound) <= 0 && b.Cmp(bound) <= 0
		}
		err := a.UnmarshalBinary(data)
		if !ok {
			mustErrorIs(t, err, pairedloss.ErrState)
			mustState(t, &a, before)
			return
		}
		mustOK(t, err)
		mustState(t, &a, data)
		// Stable replay, independent of the input buffer after successful admission.
		b := snapshot(t, &a)
		mustOK(t, a.UnmarshalBinary(b))
		mustState(t, &a, b)
	})
}

func TestAccumulatorBatchParity(t *testing.T) {
	rows := []pairedloss.Row{allValid(1, .5, 0), allValid(2, 1, 0), {}, allValid(-1, -.5, 0)}
	a := fold(t, rows)
	got, err := a.Summary()
	mustOK(t, err)
	result, err := pairedloss.ScoreRows(context.Background(), rows)
	mustOK(t, err)
	mustSummary(t, got, result.Summary)
}
