//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Standalone scenario: closed XRP/USDT return observations, engineered in basis points.
// The program checks golden events, scalar replay, gap isolation and atomic chunk replay.
// Run from the module root: go run ./examples/cusum_scenario.go.
package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/cusum"
)

const (
	// gapSlot is a missing return slot, not a numerical zero or removed observation.
	gapSlot = 9
)

// run monitors an engineered sequence of closed return slots in basis points.
// It checks exact expected events and compares independent scalar and chunk
// continuation paths against a fresh batch, without retaining caller input in a stream.
//
// Implementation:
//   - Stage 1: prepare a fixed illustrative calibration and explicit gap mask.
//   - Stage 2: compute both batch facades and compare to the analytical event ledger.
//   - Stage 3: restore scalar and chunk checkpoints, then compare final states and events.
//   - Stage 4: report only after every invariant succeeds.
//
// Behavior highlights:
//   - The gap consumes its original slot and ignores a NaN payload.
//   - Up and Down scores are computed before the dual reset; both equal six on this fixture.
//
// Errors:
//   - Propagates package errors or returns a diagnostic on an invariant mismatch.
//
// Determinism:
//   - Input order and the fixed configuration determine the exact reported event order.
//
// Complexity:
//   - Time O(n), Space O(n+e) for the explicit mask and retained independent event ledgers.
//
// AI-Hints:
//   - The data are engineered returns, not exchange-verified quotes or trading evidence.
//   - The local snapshot is trusted; durable replay needs authenticated source identity.
func run() error {
	ctx := context.Background()
	// Preserve the original fixture, including the declared missing slot.
	x := []float64{0, 2, -3, 1, 0, -2, 20, 25, 30, math.NaN(), -20, -25, -30, 0, 1}
	mask := make([]bool, len(x))
	for i := range mask {
		mask[i] = i != gapSlot // Explicitly admit every slot except the missing return.
	}
	o := cusum.Options{Scale: 10, Allowance: 0.5, Threshold: 4} // Basis-point calibration is frozen.
	// The quiet prefix does not accumulate evidence; the three large returns
	// contribute 1.5, 2 and 2.5 normalized units on either side of the gap.
	want := []cusum.Event{{Index: 8, Side: cusum.Up, Score: 6}, {Index: 12, Side: cusum.Down, Score: 6}}
	batch, err := cusum.Detect(ctx, x, mask, o)
	if err != nil {
		return err
	}
	whole, err := cusum.Analyze(ctx, x, mask, o)
	if err != nil {
		return err
	}
	if !slices.Equal(batch, want) || !slices.Equal(whole.Events, want) {
		return fmt.Errorf("unexpected golden event ledger: %v / %v", batch, whole.Events)
	}
	// The final two quiet observations leave both accumulators at positive zero.
	if whole.Final.Next != int64(len(x)) || math.Float64bits(whole.Final.Positive) != 0 || math.Float64bits(whole.Final.Negative) != 0 {
		return fmt.Errorf("unexpected final state: %+v", whole.Final)
	}

	s, err := cusum.New(o)
	if err != nil {
		return err
	}
	count := 0
	for i, v := range x {
		if i == gapSlot {
			// Exercise Restore with an independently specified expected configuration.
			next, newErr := cusum.New(o)
			if newErr != nil {
				return newErr
			}
			if restoreErr := next.Restore(s.Snapshot()); restoreErr != nil {
				return restoreErr
			}
			s = next // The old receiver is no longer used.
		}
		e, ok, pushErr := s.Push(v, mask[i])
		if pushErr != nil {
			return pushErr
		}
		if ok {
			if count >= len(want) || e != want[count] {
				return fmt.Errorf("scalar/golden mismatch at %d", i)
			}
			count++
		}
	}
	if count != len(want) || s.Snapshot() != whole.Final {
		return fmt.Errorf("scalar replay mismatch: count=%d state=%+v", count, s.Snapshot())
	}

	// A separate split before the first alarm exercises nonzero carried evidence.
	const split = 8
	first, err := cusum.Analyze(ctx, x[:split], mask[:split], o)
	if err != nil {
		return err
	}
	if len(first.Events) != 0 || first.Final.Next != split || first.Final.Positive != 3.5 {
		return fmt.Errorf("unexpected pre-alarm checkpoint: %+v", first)
	}
	resumed, err := cusum.NewFromState(first.Final)
	if err != nil {
		return err
	}
	second, err := resumed.PushBatch(ctx, x[split:], mask[split:])
	if err != nil {
		return err
	}
	joined := append(first.Clone().Events, second.Events...)
	if !slices.Equal(joined, want) || second.Final != whole.Final || resumed.Snapshot() != whole.Final {
		return fmt.Errorf("chunk replay mismatch: %v", joined)
	}
	for _, e := range joined {
		fmt.Printf("bar=%d side=%+d score=%.2f\n", e.Index, e.Side, e.Score)
	}
	fmt.Println("PASS: cusum causal restart and gap isolation")
	return nil
}

// main reports failures with nonzero status after run has checked the fixture.
// The verifier checks the complete stdout below, not only the success marker.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	// Output:
	// bar=8 side=+1 score=6.00
	// bar=12 side=-1 score=6.00
	// PASS: cusum causal restart and gap isolation
}
