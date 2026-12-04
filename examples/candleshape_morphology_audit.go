//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/candleshape_morphology_audit.go
// Data: engineered 12-slot BTC-like spot replay, not historical market evidence.
// The mask models a missing feed record; one valid flat bar models an unchanged slot.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/candleshape"
)

func run() error {
	bars := []candleshape.Bar{
		{Open: 67120, High: 67200, Low: 66500, Close: 67160},
		{Open: 67160, High: 67400, Low: 67000, Close: 67380},
		{Open: math.NaN(), High: math.Inf(1)},
		{Open: 67380, High: 67380, Low: 67380, Close: 67380},
		{Open: 67380, High: 67400, Low: 66800, Close: 67350},
		{Open: 67350, High: 67600, Low: 67300, Close: 67550},
		{Open: 67550, High: 67600, Low: 67200, Close: 67300},
		{Open: 67300, High: 67330, Low: 66700, Close: 67310},
		{Open: 67310, High: 67500, Low: 67200, Close: 67450},
		{Open: 67450, High: 67500, Low: 67350, Close: 67400},
		{Open: 67400, High: 67420, Low: 67000, Close: 67410},
		{Open: 67410, High: 67500, Low: 67350, Close: 67490},
	}
	mask := []bool{true, true, false, true, true, true, true, true, true, true, true, true}
	ctx := context.Background()
	shapes, err := candleshape.Series(ctx, bars, mask)
	if err != nil {
		return err
	}
	if len(shapes) != len(bars) {
		return fmt.Errorf("lost source indices")
	}
	// Independent integer-valued fixture expectations, not another morphology kernel.
	expected := []int{0, 4, 7, 10}
	missing, flat, measurable, candidates, matured := 0, 0, 0, 0, 0
	var absoluteDelta float64
	for i, s := range shapes {
		if !mask[i] {
			if s != (candleshape.Shape{}) {
				return fmt.Errorf("slot %d not isolated", i)
			}
			missing++
			continue
		}
		if !s.Valid {
			return fmt.Errorf("slot %d lost availability", i)
		}
		if !s.Defined {
			if s != (candleshape.Shape{Valid: true}) {
				return fmt.Errorf("slot %d bad flat state", i)
			}
			flat++
			continue
		}
		measurable++
		if math.Abs(s.Body+s.Upper+s.Lower-1) > 2*(math.Nextafter(1, 2)-1) {
			return fmt.Errorf("slot %d bad proportions", i)
		}
		scalar, err := candleshape.Describe(bars[i])
		if err != nil {
			return err
		}
		if scalar != s {
			return fmt.Errorf("slot %d scalar parity", i)
		}
		if s.Lower < .60 || s.Body > .25 {
			continue
		}
		if candidates >= len(expected) || expected[candidates] != i {
			return fmt.Errorf("unexpected candidate %d", i)
		}
		candidates++
		if i+1 < len(bars) && mask[i+1] {
			delta := bars[i+1].Close - bars[i].Close
			absoluteDelta += math.Abs(delta)
			matured++
			fmt.Printf("candidate=%d direction=%+d label_at=%d delta=%+.0f\n", i, s.Direction, i+1, delta)
		}
	}
	if missing != 1 || flat != 1 || measurable != 10 || candidates != 4 || matured != 4 || absoluteDelta != 640 {
		return fmt.Errorf("fixture invariant mismatch: missing=%d flat=%d measurable=%d candidates=%d matured=%d absoluteDelta=%g", missing, flat, measurable, candidates, matured, absoluteDelta)
	}
	// Chunk replay: no state needs to be transferred between the two calls.
	for split := 0; split <= len(bars); split++ {
		left, err := candleshape.Series(ctx, bars[:split], mask[:split])
		if err != nil {
			return err
		}
		right, err := candleshape.Series(ctx, bars[split:], mask[split:])
		if err != nil {
			return err
		}
		for i, s := range append(left, right...) {
			if s != shapes[i] {
				return fmt.Errorf("chunk mismatch at %d/%d", split, i)
			}
		}
	}
	fmt.Printf("slots=%d missing=%d flat=%d measurable=%d\n", len(bars), missing, flat, measurable)
	fmt.Printf("candidates=%d matured=%d mean_abs_delta=%.2f\n", candidates, matured, absoluteDelta/float64(matured))
	fmt.Println("PASS candleshape morphology audit")
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// candidate=0 direction=+1 label_at=1 delta=+220
// candidate=4 direction=-1 label_at=5 delta=+200
// candidate=7 direction=+1 label_at=8 delta=+140
// candidate=10 direction=+1 label_at=11 delta=+80
// slots=12 missing=1 flat=1 measurable=10
// candidates=4 matured=4 mean_abs_delta=160.00
// PASS candleshape morphology audit
