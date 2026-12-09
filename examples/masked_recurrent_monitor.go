//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Frozen recurrent inference for two sensor sessions with different lengths.
// Train a scalar feature scaler on a separate admitted reference set, then apply
// it to each active sensor value. Padded cells are not fitted or transformed.
// Compare whole-sequence and chunked inference states bit-for-bit, and aggregate
// only active outputs. Model weights are engineered, not a trained alarm head.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/ml/lstm"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/timeseries/series"
)

func run() error {
	ctx := context.Background()
	training, err := matrix.NewDense(4, 1)
	if err != nil {
		return err
	}
	if err = training.Fill([]float64{.10, .20, .30, .40}); err != nil {
		return err
	}
	fit, err := stats.FitPopulationStandardizer(training, stats.RejectConstant)
	if err != nil {
		return err
	}
	active := []float64{.10, .15, .20, .34}
	if _, err = series.Validate([]int64{0, 10, 20}, active[:3], series.GridOptions{CadenceNS: 10}); err != nil {
		return err
	}
	if _, err = series.Validate([]int64{1000}, active[3:], series.GridOptions{CadenceNS: 10}); err != nil {
		return err
	}
	feature, err := matrix.NewDense(4, 1)
	if err != nil {
		return err
	}
	if err = feature.Fill(active); err != nil {
		return err
	}
	z, err := fit.Model.Transform(feature)
	if err != nil {
		return err
	}
	x := make([]float64, 4)
	for i := range x {
		x[i], err = z.At(i, 0)
		if err != nil {
			return err
		}
	}
	wi, err := matrix.NewDense(4, 1)
	if err != nil {
		return err
	}
	if err = wi.Fill([]float64{.10, -.20, .40, .05}); err != nil {
		return err
	}
	wh, err := matrix.NewDense(4, 1)
	if err != nil {
		return err
	}
	if err = wh.Fill([]float64{.02, .01, -.03, .04}); err != nil {
		return err
	}
	model, err := lstm.Import(lstm.Weights{Input: wi, Recurrent: wh, Bias: []float64{.03, .08, .05, .01}, Hidden: 1})
	if err != nil {
		return err
	}
	full, err := model.InferSequence(ctx, lstm.Tensor3{Batch: 2, Time: 4, Features: 1, Data: []float64{x[0], x[1], x[2], 0, x[3], 0, 0, 0}}, []int{3, 1}, nil)
	if err != nil {
		return err
	}
	first, err := model.InferFinal(ctx, lstm.Tensor3{Batch: 2, Time: 2, Features: 1, Data: []float64{x[0], x[1], x[3], 0}}, []int{2, 1}, nil)
	if err != nil {
		return err
	}
	last, err := model.InferChunk(ctx, lstm.Tensor3{Batch: 2, Time: 2, Features: 1, Data: []float64{x[2], 0, 0, 0}}, []int{1, 0}, first, lstm.Options{})
	if err != nil {
		return err
	}
	for i := 0; i < 2; i++ {
		for _, p := range [][2]matrix.Matrix{{full.Final.Hidden, last.Final.Hidden}, {full.Final.Cell, last.Final.Cell}} {
			a, err := p[0].At(i, 0)
			if err != nil {
				return err
			}
			b, err := p[1].At(i, 0)
			if err != nil {
				return err
			}
			if math.Float64bits(a) != math.Float64bits(b) {
				return fmt.Errorf("state mismatch at %d", i)
			}
		}
	}
	for _, i := range []int{3, 5, 6, 7} {
		if math.Float64bits(full.Sequence.Data[i]) != 0 {
			return fmt.Errorf("nonzero padding")
		}
	}
	summary, err := stats.SummarizePopulation([]float64{full.Sequence.Data[0], full.Sequence.Data[1], full.Sequence.Data[2], full.Sequence.Data[4]})
	if err != nil {
		return err
	}
	if summary.Count != 4 {
		return fmt.Errorf("padding entered report")
	}
	fmt.Printf("sessions=%d active=%d padding=%d\n", full.Sequence.Batch, summary.Count, len(full.Sequence.Data)-len(active))
	fmt.Printf("training means=%v scales=%v\n", fit.Means, fit.Scales)
	fmt.Printf("active raw=%v standardized=%v\n", active, x)
	fmt.Printf("session 1 outputs=%v; session 2 output=%v\n", full.Sequence.Data[:3], full.Sequence.Data[4:5])
	for i := 0; i < 2; i++ {
		h, err := full.Final.Hidden.At(i, 0)
		if err != nil {
			return err
		}
		c, err := full.Final.Cell.At(i, 0)
		if err != nil {
			return err
		}
		fmt.Printf("session=%d final hidden=%.8f cell=%.8f\n", i+1, h, c)
	}
	fmt.Printf("active output mean=%.8f variance=%.8f\n", summary.Mean, summary.Variance)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// sessions=2 active=4 padding=4
}
