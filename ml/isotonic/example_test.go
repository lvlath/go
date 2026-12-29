// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic_test

import (
	"context"
	"errors"
	"fmt"
	"github.com/lvlath/go/ml/isotonic"
)

// ExampleFit_repeatedScores calibrates twelve batches of sensor alarms.
func ExampleFit_repeatedScores() {
	rows := []isotonic.Observation{obs(10, 0, 20), obs(10, 1, 2), obs(10, 0, 8), obs(10, 0, 10), obs(20, 0, 12), obs(20, 1, 8), obs(20, 0, 8), obs(20, 1, 2), obs(30, 1, 15), obs(30, 0, 5), obs(30, 1, 12), obs(30, 0, 8)}
	f, e := isotonic.Fit(context.Background(), rows)
	if e != nil {
		fmt.Println(e)
		return
	}
	b, e := f.Blocks()
	if e != nil {
		fmt.Println(e)
		return
	}
	for _, x := range b {
		fmt.Printf("%.0f: %d/%d rows=%d knots=%d\n", x.Low, x.Positives, x.Total, x.Rows, x.Knots)
	}
	// Output:
	// 10: 2/40 rows=4 knots=1
	// 20: 10/30 rows=4 knots=1
	// 30: 27/40 rows=4 knots=1
}

// ExampleFit_reversedRanking detects a reversed risk-score orientation.
func ExampleFit_reversedRanking() {
	rows := []isotonic.Observation{obs(1, 1, 1), obs(2, 1, 1), obs(3, 1, 1), obs(4, 1, 1), obs(5, 1, 1), obs(6, 1, 1), obs(7, 0, 1), obs(8, 0, 1), obs(9, 0, 1), obs(10, 0, 1), obs(11, 0, 1), obs(12, 0, 1)}
	f, e := isotonic.Fit(context.Background(), rows)
	if e != nil {
		fmt.Println(e)
		return
	}
	b, e := f.Blocks()
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("blocks=%d range=%.0f..%.0f rate=%d/%d\n", len(b), b[0].Low, b[0].High, b[0].Positives, b[0].Total)
	// Output:
	// blocks=1 range=1..12 rate=6/12
}

func exampleMap() (*isotonic.FitResult, error) {
	rows := []isotonic.Observation{obs(10, 0, 4), obs(10, 1, 1), obs(10, 0, 4), obs(10, 1, 1), obs(20, 0, 3), obs(20, 1, 2), obs(20, 0, 3), obs(20, 1, 2), obs(40, 0, 1), obs(40, 1, 4), obs(40, 0, 1), obs(40, 1, 4)}
	return isotonic.Fit(context.Background(), rows)
}

// ExampleFit_gapPolicy compares two explicit policies for intermediate scores.
func ExampleFit_gapPolicy() {
	f, e := exampleMap()
	if e != nil {
		fmt.Println(e)
		return
	}
	for _, m := range []isotonic.Interpolation{isotonic.StepLeft, isotonic.Linear} {
		p, e := f.Predict(30, m, isotonic.Reject)
		if e != nil {
			fmt.Println(e)
			return
		}
		fmt.Printf("mode=%d q=%.2f support=%d,%d\n", m, p.Probability, p.LowerBlock, p.UpperBlock)
	}
	// Output:
	// mode=1 q=0.40 support=1,2
	// mode=2 q=0.60 support=1,2
}

// ExampleFit_domainShift counts out-of-domain scores instead of hiding them.
func ExampleFit_domainShift() {
	f, e := exampleMap()
	if e != nil {
		fmt.Println(e)
		return
	}
	outside, rejected := 0, 0
	for _, s := range []float64{5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60} {
		p, e := f.Predict(s, isotonic.Linear, isotonic.Clamp)
		if e != nil {
			fmt.Println(e)
			return
		}
		if p.Outside {
			outside++
		}
		if _, e = f.Predict(s, isotonic.Linear, isotonic.Reject); errors.Is(e, isotonic.ErrOutOfRange) {
			rejected++
		} else if e != nil {
			fmt.Println(e)
			return
		}
	}
	fmt.Printf("outside=%d/12 rejected=%d/12\n", outside, rejected)
	// Output:
	// outside=5/12 rejected=5/12
}

// ExampleFit_rareEvent evaluates a frozen map on a separate engineered week.
func ExampleFit_rareEvent() {
	rows := []isotonic.Observation{obs(1, 0, 49), obs(1, 1, 1), obs(1, 0, 49), obs(1, 1, 1), obs(2, 0, 49), obs(2, 1, 1), obs(2, 0, 48), obs(2, 1, 2), obs(3, 0, 48), obs(3, 1, 2), obs(3, 0, 49), obs(3, 1, 1)}
	f, e := isotonic.Fit(context.Background(), rows)
	if e != nil {
		fmt.Println(e)
		return
	}
	b, e := f.Blocks()
	if e != nil {
		fmt.Println(e)
		return
	}
	loss := 0.0
	total := 0
	for _, x := range []isotonic.Observation{obs(1, 0, 98), obs(1, 1, 2), obs(2, 0, 97), obs(2, 1, 3), obs(3, 0, 97), obs(3, 1, 3)} {
		p, e := f.Predict(x.Score, isotonic.Linear, isotonic.Clamp)
		if e != nil {
			fmt.Println(e)
			return
		}
		d := p.Probability - float64(x.Label)
		loss += float64(x.Count) * d * d
		total += int(x.Count)
	}
	fmt.Printf("blocks=%d held-out=%d Brier=%.6f\n", len(b), total, loss/float64(total))
	// Output:
	// blocks=2 held-out=300 Brier=0.025933
}
