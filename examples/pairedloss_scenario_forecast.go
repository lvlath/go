// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

//go:build ignore

// Standalone engineered daily-return evaluation. Run this explicit file.
package main

import (
	"bytes"
	"context"
	"fmt"
	"github.com/lvlath/go/pairedloss"
	"os"
)

func run() error {
	// Engineered decimal returns; no historical performance claim. Each fold is a
	// disjoint chronological range of a single already aligned target version.
	actual := []float64{.02, -.01, .04, -.02, .01, -.03, .02, 0, .01, -.04, .02, .03}
	forecast := []float64{.01, -.005, .02, -.01, .005, -.015, .01, 0, .005, -.02, .01, .015}
	rows := make([]pairedloss.Row, len(actual))
	for i := range rows {
		rows[i] = pairedloss.Row{Actual: actual[i], Model: forecast[i], Baseline: 0, ActualValid: i != 4, ModelValid: i != 6, BaselineValid: true}
	}
	result, err := pairedloss.ScoreRows(context.Background(), rows)
	if err != nil {
		return err
	}
	var total, serial pairedloss.Accumulator
	const foldSize = 4
	for start := 0; start < len(rows); start += foldSize {
		end := min(start+foldSize, len(rows))
		var fold pairedloss.Accumulator
		for _, row := range rows[start:end] {
			if err = fold.Add(row); err != nil {
				return err
			}
			if err = serial.Add(row); err != nil {
				return err
			}
		}
		frame, e := fold.MarshalBinary()
		if e != nil {
			return e
		}
		var restored pairedloss.Accumulator
		if e = restored.UnmarshalBinary(frame); e != nil {
			return e
		}
		if e = total.Merge(&restored); e != nil {
			return e
		}
		fmt.Printf("fold [%d,%d) checkpoint=%d bytes\n", start, end, len(frame))
	}
	merged, err := total.Summary()
	if err != nil {
		return err
	}
	a, err := total.MarshalBinary()
	if err != nil {
		return err
	}
	b, err := serial.MarshalBinary()
	if err != nil {
		return err
	}
	if !bytes.Equal(a, b) || merged != result.Summary || merged.PairedCount != 10 || merged.ActualCount != 11 || !merged.LossDefined || merged.Gain <= 0 {
		return fmt.Errorf("evaluation invariant failed")
	}
	fmt.Printf("scheduled=%d paired=%d actual=%d coverage=%.2f%%\n", merged.Scheduled, merged.PairedCount, merged.ActualCount, 100*merged.Coverage)
	fmt.Printf("model MAE=%.4f baseline MAE=%.4f gain=%.4f\n", merged.ModelMAE, merged.BaseMAE, merged.Gain)
	fmt.Println("PASS pairedloss forecast evaluation")
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
