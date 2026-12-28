// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage_test

import (
	"context"
	fp "github.com/lvlath/go/evaluation/firstpassage"
	"testing"
)

// fixture encodes quiet, target, stop, both, explicit loss and absent rows.
func fixture(word []int, late bool) ([]fp.Observation, fp.Window) {
	w := fp.Window{Origin: 100, End: 100 + 10*int64(len(word)), Step: 10, AsOf: 200}
	var rows []fp.Observation
	for j, s := range word {
		if s == 5 {
			continue
		}
		at := 110 + 10*int64(j)
		o := fp.Observation{At: at, KnownAt: at, Valid: s != 4, Target: s == 1 || s == 3, Stop: s == 2 || s == 3}
		if j == 0 && late {
			o.KnownAt = 145
		}
		rows = append(rows, o)
	}
	return rows, w
}

// oracle uses a dense small calendar and independent minima, not a prefix scan.
func oracle(rows []fp.Observation, w fp.Window) fp.Result {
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
	r := fp.Result{Index: i, At: w.Origin + int64(j+1)*w.Step, KnownAt: w.Origin, Confirmed: uint64(j + 1)}
	switch {
	case obstacle <= target && obstacle <= stop && obstacle < n:
		r.Confirmed--
		if i < 0 {
			r.Outcome = fp.Pending
		} else {
			r.Outcome = fp.Censored
		}
	case target == stop && target < n:
		r.Outcome = fp.Ambiguous
	case target < stop:
		r.Outcome = fp.TargetFirst
		r.LabelValid = true
		r.TargetWon = true
	case stop < target:
		r.Outcome = fp.StopFirst
		r.LabelValid = true
	default:
		r.Outcome = fp.Timeout
		r.LabelValid = true
	}
	for k := 0; k <= j; k++ {
		if dense[k] >= 0 {
			r.KnownAt = max(r.KnownAt, rows[dense[k]].KnownAt)
		}
	}
	return r
}

func evaluate(t *testing.T, rows []fp.Observation, w fp.Window) fp.Result {
	t.Helper()
	r, e := fp.Evaluate(context.Background(), rows, w)
	if e != nil {
		t.Fatal(e)
	}
	return r
}
