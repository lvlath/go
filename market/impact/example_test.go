// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package impact_test

import (
	"context"
	"fmt"
	"github.com/lvlath/go/market/impact"
)

func ExampleMeasure_sides() {
	o, f, p := many(12, 0)
	b, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	o.Side = impact.Sell
	s, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Println(b.CostAll.RatString(), s.CostAll.RatString(), b.MarkoutMatched.RatString(), s.MarkoutMatched.RatString())
	// Output:
	// 1 -1 2 -2
}
func ExampleMeasure_delayed() {
	o, f, p := many(12, 0)
	for i := range f {
		f[i].AvailableNS = f[i].EventNS + 11
	}
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Println(r.MatchedLots, r.MoveMatched.RatString())
	// Output:
	// 12 3
}
func ExampleMeasure_coverage() {
	o, f, p := many(12, 1)
	p.CutNS = 17
	for i := range f {
		if f[i].EventNS+10 > p.CutNS {
			f[i].HasMark = false
			f[i].Mark = impact.Quote{}
			f[i].PriceTick = 104
		}
	}
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Println(r.MatchedLots, r.MissingLots, r.PendingLots, r.CostAll.RatString(), r.CostMatched.RatString())
	// Output:
	// 4 3 5 9/4 1
}
func ExampleMeasure_sequence() {
	o, f, p := many(12, 0)
	for i := range f {
		f[i].EventNS = 2
		f[i].AvailableNS = 15
		f[i].Mark = quote(12, 102, 104)
	}
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Println(r.Rows[0].Sequence, r.Rows[11].Sequence, r.Rows[11].DueNS)
	// Output:
	// 1 12 12
}
func ExampleResult_At() {
	o, f, p := many(12, 0)
	r, e := impact.Measure(context.Background(), o, f, p)
	if e != nil {
		fmt.Println(e)
		return
	}
	a, e := r.At(0)
	if e != nil {
		fmt.Println(e)
		return
	}
	a.Cost.SetInt64(9)
	f[0].PriceTick = 500
	fmt.Println(a.Cost.RatString(), r.Rows[0].Cost.RatString(), r.CostAll.RatString())
	// Output:
	// 9 1 1
}
