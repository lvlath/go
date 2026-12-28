// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test demonstrates deterministic engineering optimization pipelines.
// All observations are engineered offline fixtures with physical units, not measured
// or live industrial records. Each example separates the caller's model from the solver.
package lbfgs_test

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/optim/lbfgs"
)

// ExampleMinimize_sensorArrayCalibration fits independent offset and gain corrections
// for a twelve-channel refrigerated warehouse monitoring system.
//
// Scenario:
//   - A calibration bench records each channel at four reference temperatures in an engineered bench fixture.
//   - Offset and gain drift can produce false alarms near an operational limit.
//   - An additional 30 C check is held out of the objective and used for deployment screening.
//
// Process:
//   - Convert each raw reading to a centered, dimensionless regressor using a fixed
//     engineering range; fit corrections in degrees C, not a changing normalized dataset.
//   - Minimize mean squared calibration residuals with a complete 24-coordinate gradient.
//   - Read the detached corrections and test the worst held-out channel residual.
//
// Complexity: O(channels*references) work per objective evaluation; the solver owns
// O(History*channels) vector storage. The held-out screen is O(channels).
// AI-Hints: do not include the verification temperature in training; this screen is
// not a substitute for traceable field calibration or an uncertainty budget.
func ExampleMinimize_sensorArrayCalibration() {
	const (
		channels   = 12
		training   = 4
		parameters = 2
		midpoint   = 25.0 // C, fixed engineering basis.
		rangeC     = 20.0 // C, converts raw temperature to a dimensionless feature.
		limit      = .10  // C, predeclared demonstration acceptance threshold.
	)
	// Each row is a channel. Columns correspond to 5, 15, 35, 45 C training
	// baths and a separate 30 C verification bath. All values are synthetic.
	reference := [training + 1]float64{5, 15, 35, 45, 30}
	raw := [channels][training + 1]float64{
		{5.58, 15.71, 35.91, 46.00, 30.86},
		{4.63, 14.52, 34.29, 44.19, 29.34},
		{5.25, 15.34, 35.47, 45.56, 30.43},
		{4.16, 14.03, 33.77, 43.64, 28.83},
		{5.17, 15.20, 35.29, 45.35, 30.27},
		{5.49, 15.72, 36.09, 46.28, 30.99},
		{4.81, 14.74, 34.58, 44.49, 29.61},
		{5.37, 15.49, 35.71, 45.83, 30.66},
		{4.51, 14.37, 34.13, 44.00, 29.20},
		{5.87, 16.04, 36.36, 46.53, 31.29},
		{4.32, 14.40, 34.60, 44.68, 29.54},
		{5.27, 15.21, 35.09, 45.04, 30.12},
	}
	// The model is corrected = raw + offset + scaledGain*(raw-midpoint)/rangeC.
	// Objective writes every gradient coordinate, including zero contributions.
	objective := func(_ context.Context, x, g []float64) (float64, error) {
		clear(g)
		var loss float64
		for i, row := range raw {
			for j := 0; j < training; j++ {
				feature := (row[j] - midpoint) / rangeC
				residual := row[j] + x[parameters*i] + x[parameters*i+1]*feature - reference[j]
				loss += .5 * residual * residual
				g[parameters*i] += residual
				g[parameters*i+1] += residual * feature
			}
		}
		// Mean over the training measurements, not over channels or holdout rows.
		for i := range g {
			g[i] /= channels * training
		}
		return loss / (channels * training), nil
	}
	// Every budget and threshold is selected explicitly by the application.
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: 1e-10, C1: 1e-4, C2: .9, MaxStep: 64}
	result, err := lbfgs.Minimize(context.Background(), make([]float64, parameters*channels), objective, plan)
	if err != nil {
		fmt.Println("calibration failed:", err)
		return
	}
	correction, err := result.Point()
	if err != nil {
		fmt.Println("point unavailable:", err)
		return
	}
	// Evaluate the untouched verification bath using the fitted physical corrections.
	var before, after float64
	passed := 0
	for i, row := range raw {
		recorded := row[training]
		corrected := recorded + correction[parameters*i] + correction[parameters*i+1]*(recorded-midpoint)/rangeC
		before = math.Max(before, math.Abs(recorded-reference[training]))
		residual := math.Abs(corrected - reference[training])
		after = math.Max(after, residual)
		if residual <= limit {
			passed++
		}
	}
	fmt.Printf("channels=%d train=%d holdout=%d\n", channels, channels*training, channels)
	fmt.Printf("channel-01 offset=%+.3f C scaled-gain=%+.3f C\n", correction[0], correction[1])
	fmt.Printf("holdout max before=%.3f C after=%.3f C\n", before, after)
	fmt.Printf("screen=%d/%d within %.2f C stationary=%t\n", passed, channels, limit, result.GradientInf <= plan.GradInfTol)

	// Output:
	// channels=12 train=48 holdout=12
	// channel-01 offset=-0.792 C scaled-gain=-0.206 C
	// holdout max before=1.290 C after=0.012 C
	// screen=12/12 within 0.10 C stationary=true
}

// ExampleMinimize_regularizedPowerModel compares two explicit L2 penalties
// for an industrial power-demand model with correlated motor and fan loads.
//
// Scenario:
//   - The monitored value is incremental power above a separately measured idle baseline.
//   - The two normalized load signals are correlated in the training shifts.
//   - Regularization trades training residual for coefficient shrinkage; the solver
//     does not choose lambda or guarantee improved held-out prediction.
//
// Process: fit both fixed objectives, inspect the coefficient norm, and evaluate
// each model on the same held-out load combination without changing its parameters.
// Complexity: O(n*p) per objective; this example uses n=12 and p=2.
// AI-Hints: the penalty is lambda*||w||^2/2 and SSE is divided by 2*n; do not
// penalize an implicit intercept or multiply lambda by the sample count again.
func ExampleMinimize_regularizedPowerModel() {
	// Each engineered row is motor fraction, fan fraction, incremental kW.
	train := [][3]float64{{.20, .25, 1.36}, {.30, .33, 1.88}, {.35, .37, 2.18}, {.40, .43, 2.46},
		{.45, .46, 2.78}, {.50, .53, 3.04}, {.55, .54, 3.29}, {.60, .61, 3.66},
		{.65, .67, 3.94}, {.70, .72, 4.28}, {.80, .79, 4.76}, {.90, .91, 5.46}}
	// These held-out operating points include less correlated loads than training.
	holdout := [][3]float64{{.65, .30, 3.20}, {.30, .65, 2.50}, {.80, .55, 4.30}}
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: 1e-10, C1: 1e-4, C2: .9, MaxStep: 64}
	for _, lambda := range []float64{.01, .5} {
		// Fit through the physical origin in incremental-power coordinates.
		objective := func(_ context.Context, w, g []float64) (float64, error) {
			clear(g)
			var loss float64
			for _, row := range train {
				e := w[0]*row[0] + w[1]*row[1] - row[2]
				loss += e * e
				g[0] += e * row[0]
				g[1] += e * row[1]
			}
			count := float64(len(train))
			for i := range w {
				g[i] = g[i]/count + lambda*w[i]
			}
			return loss/(2*count) + lambda*(w[0]*w[0]+w[1]*w[1])/2, nil
		}
		result, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, objective, plan)
		if err != nil {
			fmt.Println("power fit failed:", err)
			return
		}
		w, err := result.Point()
		if err != nil {
			fmt.Println("point unavailable:", err)
			return
		}
		// Evaluate both models on exactly the same independent engineered rows.
		var sse float64
		for _, row := range holdout {
			e := w[0]*row[0] + w[1]*row[1] - row[2]
			sse += e * e
		}
		fmt.Printf("lambda=%.2f coefficients=[%.3f %.3f] kW norm=%.3f holdout-RMSE=%.3f kW\n", lambda, w[0], w[1], math.Hypot(w[0], w[1]), math.Sqrt(sse/float64(len(holdout))))
	}

	// Output:
	// lambda=0.01 coefficients=[2.934 2.986] kW norm=4.186 holdout-RMSE=0.345 kW
	// lambda=0.50 coefficients=[1.694 1.732] kW norm=2.423 holdout-RMSE=1.551 kW
}

// ExampleMinimize_scaledActuatorFit demonstrates caller-owned parameter scaling
// for a twelve-point frequency-to-voltage actuator calibration.
//
// Scenario:
//   - Offset is measured in mV and gain in mV/Hz. Raw frequencies are hundreds
//     of Hz, making their squared sensitivity far larger than the offset's.
//   - Reparameterizing gain by a fixed 1000 Hz engineering scale changes the
//     Hessian's coordinate condition, but not the physical prediction model.
//
// Process: run the same smooth least-squares objective in both bases, transform
// the gain back into physical units, and compare the measured callback costs.
// Complexity: O(n) per evaluation with two coordinates. History is solve-local.
// AI-Hints: gamma in L-BFGS is a scalar inverse scale, not feature standardization;
// when changing coordinates, transform the analytic gradient and interpretation together.
func ExampleMinimize_scaledActuatorFit() {
	// Deviations from the nominal carrier frequency (Hz), and voltage residuals (mV).
	samples := [][2]float64{{-1200, -3.54}, {-1000, -2.74}, {-800, -1.96}, {-600, -1.14}, {-400, -.34}, {-200, .46},
		{200, 2.04}, {400, 2.86}, {600, 3.65}, {800, 4.46}, {1000, 5.25}, {1200, 6.04}}
	plan := lbfgs.Plan{History: 8, MaxIterations: 300, MaxEvaluations: 3001, MaxTrials: 80, GradInfTol: 1e-5, C1: 1e-4, C2: .9, MaxStep: 1 << 30}
	for _, basis := range []struct {
		name  string
		scale float64
	}{{"physical", 1}, {"scaled", 1000}} {
		objective := func(_ context.Context, w, g []float64) (float64, error) {
			clear(g)
			var sse float64
			for _, row := range samples {
				feature := row[0] / basis.scale
				residual := w[0] + w[1]*feature - row[1]
				sse += residual * residual
				g[0] += residual
				g[1] += residual * feature
			}
			n := float64(len(samples))
			g[0] /= n
			g[1] /= n
			return sse / (2 * n), nil
		}
		basisPlan := plan
		// A conservative scaled tolerance also bounds the original-unit gradient.
		basisPlan.GradInfTol = plan.GradInfTol / basis.scale
		result, err := lbfgs.Minimize(context.Background(), []float64{0, 0}, objective, basisPlan)
		if err != nil {
			fmt.Println(basis.name, "fit failed:", err)
			return
		}
		w, err := result.Point()
		if err != nil {
			fmt.Println("point unavailable:", err)
			return
		}
		// Return the normalized gain to mV/Hz before consuming the model.
		physicalGain := w[1] / basis.scale
		// Confirm a common physical-coordinate criterion, rather than comparing
		// unrelated scaled gradients. The offset criterion is conservative in the scaled fit.
		gradient, err := result.Gradient()
		if err != nil {
			fmt.Println("gradient unavailable:", err)
			return
		}
		physicalNorm := math.Max(math.Abs(gradient[0]), math.Abs(gradient[1]*basis.scale))
		if physicalNorm > plan.GradInfTol {
			fmt.Println("physical gradient exceeds tolerance")
			return
		}
		fmt.Printf("%s offset=%.4f mV gain=%.6f mV/Hz RMSE=%.4f mV evaluations=%d\n", basis.name, w[0], physicalGain, math.Sqrt(2*result.Value), result.Evaluations)
	}

	// Output:
	// physical offset=1.2533 mV gain=0.003996 mV/Hz RMSE=0.0080 mV evaluations=45
	// scaled offset=1.2533 mV gain=0.003996 mV/Hz RMSE=0.0080 mV evaluations=7
}

// ExampleMinimize_stationaryWarmStart checks whether a previously calibrated
// flow-meter offset remains stationary on a fixed reference-bench snapshot.
//
// Scenario: twelve symmetric readings surround the saved 10 L/min reference.
// The operator allows exactly one value/gradient evaluation before deciding
// whether a full recalibration is required. No history transfer is involved.
//
// Complexity: O(n) objective work and O(d) solver storage on stationary admission.
// AI-Hints: a zero mean residual does not imply zero residual variance or accuracy
// on new operating regimes; this is a stationarity test for the chosen objective.
func ExampleMinimize_stationaryWarmStart() {
	readings := []float64{9.5, 10.5, 9.75, 10.25, 9.875, 10.125, 9.625, 10.375, 9.25, 10.75, 9.0, 11.0}
	objective := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = 0
		var sse float64
		for _, reading := range readings {
			residual := x[0] - reading
			sse += residual * residual
			g[0] += residual
		}
		n := float64(len(readings))
		g[0] /= n
		return sse / (2 * n), nil
	}
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 1, MaxTrials: 40, GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 64}
	result, err := lbfgs.Minimize(context.Background(), []float64{10}, objective, plan)
	if err != nil {
		fmt.Println("stationarity not established:", err)
		return
	}
	point, err := result.Point()
	if err != nil {
		fmt.Println("point unavailable:", err)
		return
	}
	fmt.Printf("reference=%.2f L/min residual-RMSE=%.3f L/min\n", point[0], math.Sqrt(2*result.Value))
	fmt.Printf("iterations=%d evaluations=%d last-step=%.0f gradient-inf=%.0f\n", result.Iterations, result.Evaluations, result.LastStep, result.GradientInf)

	// Output:
	// reference=10.00 L/min residual-RMSE=0.582 L/min
	// iterations=0 evaluations=1 last-step=0 gradient-inf=0
}

// ExampleMinimize_missingGradientFailsClosed demonstrates a rejected actuator-bank
// calibration after an integration defect omits channel 16 on the second evaluation.
//
// Scenario: sixteen channels have known engineering offsets. The faulty callback
// still returns a finite objective, but the last coordinate is missing on a reused
// buffer. Applying any new coefficients would be unsafe.
//
// Process: detect the poisoned entry through both sentinel causes and keep the
// previously deployed calibration outside the failed solver. No partial point exists.
// Complexity: O(channels) per invocation; the solver stops on the first bad callback.
// AI-Hints: never silently fill missing derivatives with zero or retry a different step.
func ExampleMinimize_missingGradientFailsClosed() {
	// Engineered mV corrections for a sixteen-channel acquisition rack.
	target := []float64{.4, -.3, .2, .7, -.6, .1, -.2, .5, -.4, .6, .2, -.1, .3, -.5, .8, -.7}
	calls := 0
	objective := func(_ context.Context, x, g []float64) (float64, error) {
		calls++
		var loss float64
		for i, v := range x {
			residual := v - target[i]
			loss += .5 * residual * residual
			// The deliberately defective second callback forgets the sixteenth write.
			if calls == 2 && i == len(target)-1 {
				continue
			}
			g[i] = residual
		}
		return loss, nil
	}
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 64}
	result, err := lbfgs.Minimize(context.Background(), make([]float64, len(target)), objective, plan)
	fmt.Printf("channels=%d callbacks=%d\n", len(target), calls)
	fmt.Printf("objective-error=%t nonfinite-gradient=%t nil-result=%t\n", errors.Is(err, lbfgs.ErrObjective), errors.Is(err, lbfgs.ErrNaNInf), result.IsNil())
	// The caller's explicit deployment decision uses both causes and nil publication.
	if result.IsNil() && errors.Is(err, lbfgs.ErrObjective) && errors.Is(err, lbfgs.ErrNaNInf) {
		fmt.Println("deployment=blocked; retain previous calibration")
	}

	// Output:
	// channels=16 callbacks=2
	// objective-error=true nonfinite-gradient=true nil-result=true
	// deployment=blocked; retain previous calibration
}
