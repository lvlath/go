// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

//go:build ignore

// Standalone scenario: closed XRP/USDT return observations, engineered in basis points.
package main

import (
	"context"
	"fmt"
	"github.com/lvlath/go/cusum"
	"math"
	"os"
)

func run() error {
	x := []float64{0, 2, -3, 1, 0, -2, 20, 25, 30, math.NaN(), -20, -25, -30, 0, 1}
	mask := make([]bool, len(x))
	for i := range mask {
		mask[i] = i != 9
	}
	o := cusum.Options{Scale: 10, Allowance: .5, Threshold: 4}
	batch, err := cusum.Detect(context.Background(), x, mask, o)
	if err != nil {
		return err
	}
	s, err := cusum.New(o)
	if err != nil {
		return err
	}
	count := 0
	for i, v := range x {
		if i == 9 {
			next, err := cusum.New(o)
			if err != nil {
				return err
			}
			if err = next.Restore(s.Snapshot()); err != nil {
				return err
			}
			s = next
		}
		e, ok, err := s.Push(v, mask[i])
		if err != nil {
			return err
		}
		if ok {
			if count >= len(batch) || e != batch[count] {
				return fmt.Errorf("batch/stream mismatch at %d", i)
			}
			count++
			fmt.Printf("bar=%d side=%+d score=%.2f\n", e.Index, e.Side, e.Score)
		}
	}
	if count != len(batch) || count != 2 || batch[0].Index != 8 || batch[0].Side != cusum.Up || batch[1].Index != 12 || batch[1].Side != cusum.Down || s.Snapshot().Next != int64(len(x)) {
		return fmt.Errorf("unexpected scenario result: %v", batch)
	}
	fmt.Println("PASS: cusum causal restart and gap isolation")
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
