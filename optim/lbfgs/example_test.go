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

// ExampleMinimize_pumpMaintenanceTriage demonstrates a smooth nonlinear loss
// for prioritizing inspection of an industrial pump fleet from two engineering signals.
//
// Scenario:
//   - The maintenance team records vibration RMS (mm/s), bearing temperature (C),
//     and a later confirmed inspection finding (1 = defect, 0 = no defect).
//   - A fixed earlier cohort supplies the model; a later cohort is never fitted.
//   - Explicit L2 regularization limits sensitivity to a small, correlated sample.
//   - The intercept is not penalized: it represents the log odds at reference conditions.
//
// Process:
//   - Convert physical measurements using fixed, caller-selected engineering scales.
//   - Fit an analytic mean Bernoulli negative log likelihood plus slope-only L2.
//   - Apply the detached coefficients to untouched measurements and report Brier loss,
//     inspection counts and missed defects under an illustrative fixed threshold.
//
// Complexity: O(n*p) per evaluation and O(History*p) solver storage, p=3.
// Notes: the records and threshold are engineered demonstration data, not field
// validation, a calibrated risk policy, or authorization to bypass physical alarms.
// AI-Hints: use stable log1p/exp branches; never compute log(1+exp(z)) directly
// for arbitrary logits. Keep inspection outcomes and future measurements out of training.
func ExampleMinimize_pumpMaintenanceTriage() {
	type inspection struct {
		vibration float64 // RMS velocity in mm/s, at a fixed operating regime.
		bearingC  float64 // Bearing temperature in degrees C.
		defect    float64 // Confirmed inspection label, available after the measurement.
	}
	const (
		vibrationRef     = 4.0
		vibrationScale   = 2.0
		temperatureRef   = 70.0
		temperatureScale = 10.0
		lambda           = .08
		inspectAt        = .55
		parameters       = 3
	)
	// Earlier engineered inspections, with both labels at overlapping signal levels.
	// Keeping ambiguous observations avoids a trivially separable demonstration.
	training := []inspection{
		{1.4, 54, 0}, {2.1, 59, 0}, {2.8, 64, 0}, {3.4, 61, 0},
		{3.1, 74, 1}, {3.8, 68, 0}, {4.2, 63, 0}, {4.5, 76, 1},
		{4.8, 69, 0}, {5.1, 73, 1}, {5.3, 80, 1}, {5.6, 65, 0},
		{6.0, 78, 1}, {6.4, 83, 1}, {6.7, 74, 1}, {7.1, 87, 1},
	}
	// A later, separate cohort under the same fixed feature schema.
	holdout := []inspection{
		{2.0, 58, 0}, {3.2, 67, 0}, {3.9, 77, 1}, {4.3, 68, 0},
		{5.4, 74, 1}, {6.3, 82, 1}, {4.6, 75, 0}, {6.8, 79, 1},
	}
	// The feature basis is fixed before optimization and is identical at inference.
	features := func(row inspection) [parameters]float64 {
		return [parameters]float64{1, (row.vibration - vibrationRef) / vibrationScale, (row.bearingC - temperatureRef) / temperatureScale}
	}
	// Stable sigmoid avoids positive exponential overflow in either logit tail.
	probability := func(z float64) float64 {
		if z >= 0 {
			return 1 / (1 + math.Exp(-z))
		}
		e := math.Exp(z)
		return e / (1 + e)
	}
	// Evaluate only the fixed earlier cohort, with a complete analytic derivative.
	objective := func(ctx context.Context, w, g []float64) (float64, error) {
		clear(g) // Explicitly write zeros before accumulating all sample derivatives.
		var loss float64
		for _, row := range training {
			// An expensive application objective must cooperate with solver cancellation.
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			x := features(row)
			z := w[0]*x[0] + w[1]*x[1] + w[2]*x[2]
			// softplus(z)-label*z, arranged without cancellation of a large positive z.
			if z >= 0 {
				loss += (1-row.defect)*z + math.Log1p(math.Exp(-z))
			} else {
				loss += -row.defect*z + math.Log1p(math.Exp(z))
			}
			delta := probability(z) - row.defect
			for j := range g {
				g[j] += delta * x[j]
			}
		}
		// Average the data loss; penalize the two slopes, not the intercept.
		n := float64(len(training))
		loss /= n
		for j := range g {
			g[j] /= n
			if j != 0 {
				loss += lambda * w[j] * w[j] / 2
				g[j] += lambda * w[j]
			}
		}
		return loss, nil
	}
	// All policy fields are explicit; this profile is not a library default.
	plan := lbfgs.Plan{
		History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40,
		GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 64,
	}
	result, err := lbfgs.Minimize(context.Background(), make([]float64, parameters), objective, plan)
	if err != nil {
		fmt.Println("maintenance fit failed:", err)
		return
	}
	w, err := result.Point()
	if err != nil {
		fmt.Println("coefficients unavailable:", err)
		return
	}
	// Compare with the earlier cohort's frozen event rate, not the holdout rate.
	var prior float64
	for _, row := range training {
		prior += row.defect
	}
	prior /= float64(len(training))
	var brier, baseline float64
	var inspect, truePositive, missed int
	for _, row := range holdout {
		x := features(row)
		p := probability(w[0]*x[0] + w[1]*x[1] + w[2]*x[2])
		delta, priorDelta := p-row.defect, prior-row.defect
		brier += delta * delta
		baseline += priorDelta * priorDelta
		if p >= inspectAt {
			inspect++
			if row.defect == 1 {
				truePositive++
			}
		} else if row.defect == 1 {
			missed++
		}
	}
	fmt.Printf("train=%d holdout=%d lambda=%.2f train-prior=%.3f\n", len(training), len(holdout), lambda, prior)
	fmt.Printf("holdout Brier model=%.3f prior=%.3f stationary=%t\n", brier/float64(len(holdout)), baseline/float64(len(holdout)), result.GradientInf <= plan.GradInfTol)
	fmt.Printf("threshold=%.2f inspect=%d confirmed=%d missed=%d\n", inspectAt, inspect, truePositive, missed)
	// Inspection counts are a separate caller decision; the solver publishes no risk policy.

	// Output:
	// train=16 holdout=8 lambda=0.08 train-prior=0.500
	// holdout Brier model=0.114 prior=0.250 stationary=true
	// threshold=0.55 inspect=5 confirmed=4 missed=0
}

// ExampleMinimize_thermalRelaxation estimates the positive time constant and
// initial temperature excess of a cooling enclosure after a controlled shutdown.
// It demonstrates a genuinely nonlinear physical fit with a caller-owned change
// of coordinates, rather than clipping a solver trial to a forbidden boundary.
//
// Scenario:
//   - Ambient temperature is independently measured at 20 C and held fixed.
//   - Twelve earlier samples identify the cooling curve; four later samples
//     are used only for verification. The observations are engineered bench data.
//   - Positive amplitude and time constant are required by this model. Their
//     logarithmic coordinates are unconstrained, so no projected step is needed.
//
// Process:
//   - Fit dimensionless log-amplitude/log-time parameters with the full analytic
//     gradient of the scaled temperature residual loss.
//   - Convert the detached point back to degrees C and minutes.
//   - Compare holdout RMSE against the initial model and a declared screening limit.
//
// Complexity: O(n) objective work for n temperature samples; O(History) solver
// vector storage for two coordinates. The independent holdout scan costs O(h).
// AI-Hints:
//   - Apply the chain rule to both log parameters; do not clip x or differentiate
//     in physical coordinates while passing logarithmic coordinates to Minimize.
//   - This is a one-regime, fixed-ambient model, not a certified thermal safety limit.
func ExampleMinimize_thermalRelaxation() {
	const (
		ambient        = 20.0 // C, independently measured ambient temperature.
		amplitudeScale = 20.0 // C, reference excess and residual scaling.
		timeScale      = 10.0 // min, reference time constant.
		screenRMSE     = 0.15 // C, illustrative verification limit fixed before fitting.
		parameters     = 2    // log-amplitude and log-time constant.
	)
	// Each row contains elapsed minutes since shutdown and measured degrees C.
	train := [][2]float64{{0, 44.02}, {2, 41.45}, {4, 39.24}, {6, 37.19}, {8, 35.40}, {10, 33.80},
		{12, 32.30}, {14, 31.05}, {16, 29.87}, {18, 28.85}, {20, 27.93}, {22, 27.09}}
	// Later bench readings are held out of the objective and of parameter selection.
	holdout := [][2]float64{{24, 26.35}, {28, 25.07}, {32, 24.05}, {36, 23.24}}
	// The physical model is ambient + A*exp(-t/tau), with A,tau strictly positive.
	objective := func(ctx context.Context, x, g []float64) (float64, error) {
		amplitude := amplitudeScale * math.Exp(x[0])
		tau := timeScale * math.Exp(x[1])
		// Floating-point exponentiation can still leave the physical domain.
		// An invalid model is a caller error, not a rejected trial to silently retry.
		if amplitude <= 0 || tau <= 0 || math.IsInf(amplitude, 0) || math.IsInf(tau, 0) {
			return 0, errors.New("thermal model parameters outside finite positive range")
		}
		// Initialize both derivatives on every call; accumulate in fixed row order.
		clear(g)
		var loss float64
		for _, row := range train {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			ratio := row[0] / tau
			excess := amplitude * math.Exp(-ratio)
			residual := (ambient + excess - row[1]) / amplitudeScale
			loss += 0.5 * residual * residual
			// dT/dlog(A) = excess; dT/dlog(tau) = excess*t/tau.
			g[0] += residual * (excess / amplitudeScale)
			g[1] += residual * (excess / amplitudeScale) * ratio
		}
		// Normalize value and gradient by exactly the same training count.
		n := float64(len(train))
		for i := range g {
			g[i] /= n
		}
		return loss / n, nil
	}
	// Zero log coordinates correspond to 20 C excess and 10 min time constant.
	start := make([]float64, parameters)
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: 1e-10, C1: 1e-4, C2: .9, MaxStep: 64}
	result, err := lbfgs.Minimize(context.Background(), start, objective, plan)
	if err != nil {
		fmt.Println("thermal fit failed:", err)
		return
	}
	point, err := result.Point()
	if err != nil {
		fmt.Println("point unavailable:", err)
		return
	}
	// Evaluate a frozen model in physical units on the independent verification rows.
	rmse := func(amplitude, tau float64) float64 {
		var sse float64
		for _, row := range holdout {
			r := ambient + amplitude*math.Exp(-row[0]/tau) - row[1]
			sse += r * r
		}
		return math.Sqrt(sse / float64(len(holdout)))
	}
	amplitude := amplitudeScale * math.Exp(point[0])
	tau := timeScale * math.Exp(point[1])
	before, after := rmse(amplitudeScale, timeScale), rmse(amplitude, tau)
	fmt.Printf("train=%d holdout=%d ambient=%.1f C\n", len(train), len(holdout), ambient)
	fmt.Printf("amplitude=%.3f C time-constant=%.3f min\n", amplitude, tau)
	fmt.Printf("holdout RMSE before=%.3f C after=%.3f C\n", before, after)
	fmt.Printf("stationary=%t screen=%t\n", result.GradientInf <= plan.GradInfTol, after <= screenRMSE)

	// Output:
	// train=12 holdout=4 ambient=20.0 C
	// amplitude=23.998 C time-constant=18.031 min
	// holdout RMSE before=3.645 C after=0.015 C
	// stationary=true screen=true
}
