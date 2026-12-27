// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package orderbook_test

import (
	"context"
	"errors"
	"fmt"
	"github.com/lvlath/go/market/orderbook"
)

// ExampleAnalyze_depth compares the top quote with the twelve-level liquidity feature.
func ExampleAnalyze_depth() {
	b, a := book(12, 12)
	for _, k := range []int{1, 12} {
		r, e := orderbook.Analyze(context.Background(), b, a, k)
		if e != nil {
			fmt.Println(e)
			return
		}
		m, e := r.Metrics()
		if e != nil {
			fmt.Println(e)
			return
		}
		fmt.Printf("K=%d W=%s I=%s\n", k, m.WeightedMid.RatString(), m.Imbalance.RatString())
	}
	// Output:
	// K=1 W=200001 I=0
	// K=12 W=200001 I=5/38
}

// ExampleAnalyze_asymmetry examines a deep bid queue against a thin offer.
func ExampleAnalyze_asymmetry() {
	b, a := book(16, 12)
	b[0].VolumeLots = 99
	a[0].VolumeLots = 1
	r, e := orderbook.Analyze(context.Background(), b, a, 12)
	if e != nil {
		fmt.Println(e)
		return
	}
	m, e := r.Metrics()
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("mid=%s weighted=%s counts=%d/%d\n", m.Mid.RatString(), m.WeightedMid.RatString(), m.BidCount, m.AskCount)
	// Output:
	// mid=200001 weighted=10000099/50 counts=16/12
}

// ExampleAnalyze_tail rejects a malformed update even for an L1 feature.
func ExampleAnalyze_tail() {
	b, a := book(12, 15)
	a[14].VolumeLots = 0
	r, e := orderbook.Analyze(context.Background(), b, a, 1)
	fmt.Println("rejected:", r == nil && errors.Is(e, orderbook.ErrVolume))
	// Output:
	// rejected: true
}

// ExampleSnapshotResult_Metrics demonstrates isolation from a recycled feed buffer.
func ExampleSnapshotResult_Metrics() {
	b, a := book(12, 12)
	r, e := orderbook.Analyze(context.Background(), b, a, 1)
	if e != nil {
		fmt.Println(e)
		return
	}
	m, e := r.Metrics()
	if e != nil {
		fmt.Println(e)
		return
	}
	m.Mid.Num().SetInt64(0)
	b[0] = orderbook.Level{}
	a[11] = orderbook.Level{}
	m, e = r.Metrics()
	if e != nil {
		fmt.Println(e)
		return
	}
	tail, e := r.Ask(11)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Println(m.Mid.RatString(), tail.PriceTick)
	// Output:
	// 200001 200035
}

// ExampleAnalyze_mirror checks directional consistency on a reflected price grid.
func ExampleAnalyze_mirror() {
	b, a := book(12, 13)
	b[0].VolumeLots = 3
	r, e := orderbook.Analyze(context.Background(), b, a, 1)
	if e != nil {
		fmt.Println(e)
		return
	}
	m, e := r.Metrics()
	if e != nil {
		fmt.Println(e)
		return
	}
	for i := range b {
		b[i].PriceTick = 400000 - b[i].PriceTick
	}
	for i := range a {
		a[i].PriceTick = 400000 - a[i].PriceTick
	}
	r, e = orderbook.Analyze(context.Background(), a, b, 1)
	if e != nil {
		fmt.Println(e)
		return
	}
	v, e := r.Metrics()
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("I=%s -> %s; spread=%d -> %d\n", m.Imbalance.RatString(), v.Imbalance.RatString(), m.SpreadTicks, v.SpreadTicks)
	// Output:
	// I=1/2 -> -1/2; spread=2 -> 2
}
