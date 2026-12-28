// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage_test exercises only the public episode-labeling contract.
// Test data and independent witnesses do not use private production helpers.
package firstpassage_test

import (
	"context"
	"errors"
	"math/big"
	"testing"

	"github.com/lvlath/go/evaluation/firstpassage"
)

// fixture maps six test states into a sparse source snapshot on a small exact grid.
// State codes are test data, not production outcome codes. An absent state emits no row.
// A late first observation is available at 145; AsOf covers the constructed source.
// Time and space are O(len(word)); production never calls this helper.
func fixture(word []int, late bool) ([]firstpassage.Observation, firstpassage.Window) {
	w := firstpassage.Window{Origin: 100, End: 100 + 10*int64(len(word)), Step: 10, AsOf: max(200, 100+10*int64(len(word)))}
	// Reserve at most one row per supplied state; gaps are not materialized.
	rows := make([]firstpassage.Observation, 0, len(word))
	for j, s := range word {
		if s == 5 {
			continue
		}
		at := 110 + 10*int64(j)
		o := firstpassage.Observation{At: at, KnownAt: at, Valid: s != 4, Target: s == 1 || s == 3, Stop: s == 2 || s == 3}
		if j == 0 && late {
			o.KnownAt = 145
		}
		rows = append(rows, o)
	}
	return rows, w
}

// oracle reconstructs a deliberately small dense calendar and finds independent minima.
// It finds the first target, stop and observation obstacle across the entire calendar,
// resolves their ordering, then independently reduces the required availability times.
// Only bounded, representable test coordinates are admitted to this oracle; production
// must never allocate this calendar. Time and space O(n+len(rows)) for n small ticks.
func oracle(rows []firstpassage.Observation, w firstpassage.Window) firstpassage.Result {
	n := int((w.End - w.Origin) / w.Step)
	dense := make([]int, n)
	for j := range dense {
		dense[j] = -1
	}
	for i, o := range rows {
		dense[int((o.At-w.Origin)/w.Step)-1] = i
	}
	target, stop, obstacle := n, n, n
	for j, i := range dense {
		if i < 0 || !rows[i].Valid {
			if obstacle == n {
				obstacle = j
			}
			continue
		}
		if rows[i].Target && target == n {
			target = j
		}
		if rows[i].Stop && stop == n {
			stop = j
		}
	}
	j := min(target, stop, obstacle, n-1)
	i := dense[j]
	r := firstpassage.Result{Index: i, At: w.Origin + int64(j+1)*w.Step, KnownAt: w.Origin, Confirmed: uint64(j + 1)}
	switch {
	case obstacle <= target && obstacle <= stop && obstacle < n:
		r.Confirmed--
		if i < 0 {
			r.Outcome = firstpassage.Pending
		} else {
			r.Outcome = firstpassage.Censored
		}
	case target == stop && target < n:
		r.Outcome = firstpassage.Ambiguous
	case target < stop:
		r.Outcome = firstpassage.TargetFirst
		r.LabelValid = true
		r.TargetWon = true
	case stop < target:
		r.Outcome = firstpassage.StopFirst
		r.LabelValid = true
	default:
		r.Outcome = firstpassage.Timeout
		r.LabelValid = true
	}
	for k := 0; k <= j; k++ {
		if dense[k] >= 0 {
			r.KnownAt = max(r.KnownAt, rows[dense[k]].KnownAt)
		}
	}
	return r
}

// evaluate requires successful public admission before returning a comparable value.
// The caller owns the original source; errors fail at the invoking test site.
func evaluate(t *testing.T, rows []firstpassage.Observation, w firstpassage.Window) firstpassage.Result {
	t.Helper()
	r, e := firstpassage.Evaluate(context.Background(), rows, w)
	if e != nil {
		t.Fatal(e)
	}
	return r
}

// reject checks the exact zero-result failure contract and wrapped sentinel identity.
func reject(ctx context.Context, t *testing.T, rows []firstpassage.Observation, w firstpassage.Window, want error) {
	t.Helper()
	r, e := firstpassage.Evaluate(ctx, rows, w)
	if r != (firstpassage.Result{}) || !errors.Is(e, want) {
		t.Fatalf("got %+v, %v; want zero, %v", r, e, want)
	}
}

// logicalContext provides deterministic cancellation by counting observed Err polls.
// It belongs to one test goroutine and is not used as a concurrent context.
type logicalContext struct {
	context.Context
	calls, at int
}

// Err publishes cancellation on and after the selected logical checkpoint.
func (c *logicalContext) Err() error {
	c.calls++
	if c.calls >= c.at {
		return context.Canceled
	}
	return nil
}

// oracleWindow admits arbitrary windows using signed order and arbitrary-precision remainder.
// Its arithmetic is independent of the production representation and bounded by int64 input width.
func oracleWindow(w firstpassage.Window) bool {
	return w.Origin < w.End && w.Step > 0 && w.AsOf >= w.Origin && oracleOnGrid(w.End, w)
}

// oracleOnGrid tests a coordinate by exact big.Int subtraction and divisibility.
// The caller establishes positive spacing; this helper never constructs a dense calendar.
func oracleOnGrid(at int64, w firstpassage.Window) bool {
	if at <= w.Origin || at > w.End {
		return false
	}
	delta := new(big.Int).Sub(big.NewInt(at), big.NewInt(w.Origin))
	return delta.Mod(delta, big.NewInt(w.Step)).Sign() == 0
}
