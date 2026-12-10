//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Predictive maintenance: calibrate a sensor against known loads on a frozen
// training design, compare regularized regression, and reconstruct a correlated
// three-channel calibration manifold. Feed an independently defined event code
// sequence to a hidden-state filter; no retrospective state enters live decisions.
// All observations are engineered fixtures with explicit physical meaning.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/econometrics/hmm"
	"github.com/lvlath/go/ml/ols"
	"github.com/lvlath/go/ml/pca"
	"github.com/lvlath/go/ml/ridge"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
)

func dense(r, c int, v []float64) (*matrix.Dense, error) {
	m, err := matrix.NewDense(r, c)
	if err != nil {
		return nil, err
	}
	if err = m.Fill(v); err != nil {
		return nil, err
	}
	return m, nil
}
func run() error {
	ctx := context.Background()
	train, err := dense(6, 2, []float64{5, 20, 10, 27, 15, 22, 20, 31, 25, 19, 30, 29})
	if err != nil {
		return err
	}
	y := make([]float64, train.Rows()) // engineered labels in volts, not measured observations
	// Deliberately construct an exactly linear calibration on the same declared design.
	for i := range y {
		load, err := train.At(i, 0)
		if err != nil {
			return err
		}
		temp, err := train.At(i, 1)
		if err != nil {
			return err
		}
		y[i] = 0.5 + 0.1*load + 0.01*temp
	}
	scaler, err := stats.FitPopulationStandardizer(train, stats.RejectConstant)
	if err != nil {
		return err
	}
	hold, err := dense(2, 2, []float64{12, 26, 35, 24})
	if err != nil {
		return err
	}
	z, err := scaler.Model.Transform(hold)
	if err != nil {
		return err
	}
	if z.Rows() != 2 || z.Cols() != 2 {
		return fmt.Errorf("frozen feature shape")
	}
	ol, err := ols.FitStandardized(ctx, train, y)
	if err != nil {
		return err
	}
	rr, err := ridge.FitStandardized(ctx, train, y, 0.2)
	if err != nil {
		return err
	}
	op, err := ol.Model.Predict(ctx, hold)
	if err != nil {
		return err
	}
	rp, err := rr.Model.Predict(ctx, hold)
	if err != nil {
		return err
	}
	if math.Abs(op[0]-1.96) > 1e-9 || math.Abs(op[1]-4.24) > 1e-9 || !(rp[1] > rp[0]) || rr.Penalty <= 0 {
		return fmt.Errorf("calibration failure")
	}
	correlated, err := dense(5, 3, []float64{20, 30, 40, 22, 32, 42, 24, 34, 44, 26, 36, 46, 28, 38, 48})
	if err != nil {
		return err
	}
	pc, err := pca.FitWithComponents(ctx, correlated, 1)
	if err != nil {
		return err
	}
	future, err := dense(1, 3, []float64{32, 42, 52})
	if err != nil {
		return err
	}
	scores, err := pc.Model.Transform(ctx, future)
	if err != nil {
		return err
	}
	restored, err := pc.Model.InverseTransform(ctx, scores)
	if err != nil {
		return err
	}
	v, err := restored.At(0, 0)
	if err != nil {
		return err
	}
	if pc.Rank != 1 || math.Abs(v-32) > 1e-8 {
		return fmt.Errorf("reconstruction failure")
	}
	a, err := dense(2, 2, []float64{1, 0, 0, 1})
	if err != nil {
		return err
	}
	b, err := dense(2, 2, []float64{.9, .1, .1, .9})
	if err != nil {
		return err
	}
	model, err := hmm.NewCategorical(hmm.CategoricalSpec{Common: hmm.Common{Prior: []float64{.5, .5}, Transition: a}, Emission: b})
	if err != nil {
		return err
	}
	codes := []uint32{0, 1, 1, 1}
	live, err := model.FilterWithHistory(ctx, codes)
	if err != nil {
		return err
	}
	review, err := model.Smooth(ctx, codes)
	if err != nil {
		return err
	}
	p0, err := live.Posterior.At(0, 0)
	if err != nil {
		return err
	}
	q0, err := review.Posterior.At(0, 0)
	if err != nil {
		return err
	}
	if math.Abs(p0-.9) > 1e-12 || q0 >= .02 {
		return fmt.Errorf("causal filter confused with smoother")
	}
	fmt.Printf("calibration heldout=%.2f,%.2f volts; PCA rank=%d\n", op[0], op[1], pc.Rank)
	fmt.Printf("live initial normal=%.6f retrospective normal=%.6f\n", p0, q0)
	fmt.Printf("ridge heldout=%.6f,%.6f volts objective=%.8f penalty=%.8f\n", rp[0], rp[1], rr.Objective, rr.Penalty)
	fmt.Printf("PCA eigenvalues=%v retained variance=%v reconstructed first channel=%.6f\n", pc.Eigenvalues, pc.ExplainedVarianceRatio, v)
	fmt.Printf("training scaler means=%v scales=%v\n", scaler.Means, scaler.Scales)
	for i, code := range codes {
		a, err := live.Posterior.At(i, 0)
		if err != nil {
			return err
		}
		b, err := review.Posterior.At(i, 0)
		if err != nil {
			return err
		}
		fmt.Printf("t=%d code=%d filtered normal=%.6f smoothed normal=%.6f\n", i, code, a, b)
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// calibration heldout=1.96,4.24 volts; PCA rank=1
}
