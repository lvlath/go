//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run explicitly from the module root: go run examples/optimizer_regression.go.
// The scenario compares a generic optimizer with a specialized ridge solver on
// the same immutable matrix and a separately reconstructed normal-equation oracle.
// All measurements are engineered equipment-load fixtures, not field records.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/ml/ridge"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/optim/lbfgs"
)

const (
	features             = 3    // Independent motor, fan and pump fractional loads.
	penalty              = .15  // L2 strength in the original predictor basis.
	gradientTolerance    = 1e-8 // Common normal-equation residual tolerance.
	coefficientTolerance = 1e-7 // Agreement with the independent SPD solution.
)

// loadRow stores one engineered load observation in original physical units.
// Incremental kW excludes a separately measured idle baseline; no intercept is fitted.
type loadRow struct {
	x  [features]float64
	kw float64
}

// normalEquations reconstructs the small SPD reference directly from raw rows.
// Its matrix and right-hand side are independent of the fitted library artifacts.
// Complexity: O(n*p^2) time, O(p^2) storage with p=3.
func normalEquations(rows []loadRow) ([features][features]float64, [features]float64) {
	var a [features][features]float64
	var b [features]float64
	n := float64(len(rows))
	// Accumulate X^T X/n and X^T y/n in increasing row/feature order.
	for _, row := range rows {
		for j := 0; j < features; j++ {
			b[j] += row.x[j] * row.kw / n
			for k := 0; k < features; k++ {
				a[j][k] += row.x[j] * row.x[k] / n
			}
		}
	}
	// Positive L2 makes the origin-constrained reference strictly positive definite.
	for j := 0; j < features; j++ {
		a[j][j] += penalty
	}
	return a, b
}

// solveReference solves the small well-conditioned normal equations by Cholesky.
// It is a scenario-only independent oracle, not a replacement for ridge's QR kernel.
// Complexity: O(p^3) time, O(p^2) storage; reject nonpositive or nonfinite pivots.
func solveReference(a [features][features]float64, b [features]float64) ([features]float64, error) {
	var l [features][features]float64
	var z, w [features]float64
	// Form the lower triangular factor A=L*L^T using direct small-matrix arithmetic.
	for i := 0; i < features; i++ {
		for j := 0; j <= i; j++ {
			v := a[i][j]
			for k := 0; k < j; k++ {
				v -= l[i][k] * l[j][k]
			}
			if i == j {
				if !(v > 0) || math.IsInf(v, 0) {
					return w, fmt.Errorf("nonpositive or nonfinite reference pivot %d", i)
				}
				l[i][j] = math.Sqrt(v)
			} else {
				l[i][j] = v / l[j][j]
			}
		}
	}
	// Forward substitution obtains z in L*z=b.
	for i := 0; i < features; i++ {
		v := b[i]
		for j := 0; j < i; j++ {
			v -= l[i][j] * z[j]
		}
		z[i] = v / l[i][i]
	}
	// Back substitution obtains w in L^T*w=z.
	for i := features - 1; i >= 0; i-- {
		v := z[i]
		for j := i + 1; j < features; j++ {
			v -= l[j][i] * w[j]
		}
		w[i] = v / l[i][i]
	}
	return w, nil
}

// verifyCoefficients checks the normal-equation infinity residual and reference
// coefficient difference. The positive penalty supplies a strong-convexity bound.
// Returns an error instead of printing PASS for nonfinite or inconsistent outputs.
func verifyCoefficients(name string, w []float64, a [features][features]float64, b, reference [features]float64) (float64, float64, error) {
	if len(w) != features {
		return 0, 0, fmt.Errorf("%s coefficient dimension %d", name, len(w))
	}
	var norm, delta float64
	for i := 0; i < features; i++ {
		if math.IsNaN(w[i]) || math.IsInf(w[i], 0) {
			return 0, 0, fmt.Errorf("%s nonfinite coefficient", name)
		}
		v := -b[i]
		for j := 0; j < features; j++ {
			v += a[i][j] * w[j]
		}
		norm = math.Max(norm, math.Abs(v))
		delta = math.Max(delta, math.Abs(w[i]-reference[i]))
	}
	if !(norm <= gradientTolerance && delta <= coefficientTolerance) {
		return norm, delta, fmt.Errorf("%s residual=%g coefficient difference=%g", name, norm, delta)
	}
	return norm, delta, nil
}

// objectiveFor binds a fixed matrix and response to the exact ridge objective.
// No feature centering, intercept, or hidden regularization normalization is used.
// The same matrix object is passed to ridge.FitThroughOrigin by the caller.
// Complexity: O(n*p) value/gradient evaluation with one borrowed writable vector.
func objectiveFor(design matrix.Matrix, y []float64) lbfgs.Objective {
	return func(ctx context.Context, w, g []float64) (float64, error) {
		clear(g) // Write every coordinate, including zero derivatives.
		var sse, squaredNorm float64
		for i, target := range y {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			var row [features]float64
			var prediction float64
			// Read the actual shared matrix, not a parallel regression design.
			for j := 0; j < features; j++ {
				v, err := design.At(i, j)
				if err != nil {
					return 0, err
				}
				row[j] = v
				prediction += v * w[j]
			}
			residual := prediction - target
			sse += residual * residual
			for j, v := range row {
				g[j] += residual * v
			}
		}
		n := float64(len(y))
		for j, v := range w {
			g[j] = g[j]/n + penalty*v
			squaredNorm += v * v
		}
		return sse/(2*n) + penalty*squaredNorm/2, nil
	}
}

// run builds one shared design, solves it twice, and checks both artifacts
// against independent normal equations before reporting a deterministic PASS.
func run() error {
	ctx := context.Background()
	// Twelve fixed shift snapshots: motor/fan/pump fractional load and kW above idle.
	rows := []loadRow{
		{[features]float64{.20, .75, .35}, 2.61}, {[features]float64{.85, .20, .40}, 4.29},
		{[features]float64{.35, .40, .80}, 3.16}, {[features]float64{.70, .70, .25}, 4.51},
		{[features]float64{.15, .30, .90}, 2.30}, {[features]float64{.95, .55, .55}, 5.42},
		{[features]float64{.40, .90, .20}, 3.54}, {[features]float64{.60, .25, .75}, 3.90},
		{[features]float64{.30, .65, .60}, 3.27}, {[features]float64{.80, .35, .15}, 3.96},
		{[features]float64{.50, .45, .45}, 3.45}, {[features]float64{.25, .15, .70}, 2.18},
	}
	// Stage 1: prepare the real matrix and response in original row/column order.
	design, err := matrix.NewZeros(len(rows), features)
	if err != nil {
		return err
	}
	y := make([]float64, len(rows))
	for i, row := range rows {
		for j, v := range row.x {
			if err = design.Set(i, j, v); err != nil {
				return err
			}
		}
		y[i] = row.kw
	}
	// Stage 2: solve the same origin-constrained regularized objective via QR and L-BFGS.
	ridgeResult, err := ridge.FitThroughOrigin(ctx, design, y, penalty)
	if err != nil {
		return fmt.Errorf("ridge: %w", err)
	}
	if ridgeResult.IsNil() || ridgeResult.Model == nil {
		return fmt.Errorf("ridge model unavailable")
	}
	rw, intercept := ridgeResult.Model.Coefficients()
	if intercept != 0 || math.Signbit(intercept) {
		return fmt.Errorf("origin constraint violated")
	}
	plan := lbfgs.Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: gradientTolerance, C1: 1e-4, C2: .9, MaxStep: 64}
	fn := objectiveFor(design, y)
	optimized, err := lbfgs.Minimize(ctx, make([]float64, features), fn, plan)
	if err != nil {
		return fmt.Errorf("lbfgs: %w", err)
	}
	lw, err := optimized.Point()
	if err != nil {
		return err
	}
	// Stage 3: independently reconstruct and solve the normal equations from raw rows.
	a, b := normalEquations(rows)
	ref, err := solveReference(a, b)
	if err != nil {
		return err
	}
	rn, rd, err := verifyCoefficients("ridge", rw, a, b, ref)
	if err != nil {
		return err
	}
	ln, ld, err := verifyCoefficients("lbfgs", lw, a, b, ref)
	if err != nil {
		return err
	}
	// Re-evaluate both coefficient vectors on the shared objective after fitting.
	// These caller-side audits are not counted as solver callback invocations.
	rv, err := fn(ctx, rw, make([]float64, features))
	if err != nil {
		return err
	}
	lv, err := fn(ctx, lw, make([]float64, features))
	if err != nil {
		return err
	}
	if math.Abs(rv-lv) > 1e-12 || math.Abs(lv-optimized.Value) > 1e-12 {
		return fmt.Errorf("objective disagreement: ridge=%g lbfgs=%g result=%g", rv, lv, optimized.Value)
	}
	// Only after all checks, report physically interpreted coefficients and a PASS.
	fmt.Printf("rows=%d predictors=%d lambda=%.2f intercept=%.0f\n", len(rows), features, penalty, intercept)
	fmt.Printf("normal-equations coefficients=[%.6f %.6f %.6f] kW\n", ref[0], ref[1], ref[2])
	fmt.Printf("ridge coefficients=[%.6f %.6f %.6f] objective=%.9f residual<=1e-8:%t delta<=1e-7:%t\n", rw[0], rw[1], rw[2], rv, rn <= gradientTolerance, rd <= coefficientTolerance)
	fmt.Printf("lbfgs coefficients=[%.6f %.6f %.6f] objective=%.9f residual<=1e-8:%t delta<=1e-7:%t\n", lw[0], lw[1], lw[2], lv, ln <= gradientTolerance, ld <= coefficientTolerance)
	fmt.Printf("lbfgs iterations=%d evaluations=%d skipped=%d\n", optimized.Iterations, optimized.Evaluations, optimized.SkippedPairs)
	fmt.Println("optimizer-regression: PASS")
	return nil
}

// main delegates to the scenario and preserves a nonzero exit status on failure.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// rows=12 predictors=3 lambda=0.15 intercept=0
// normal-equations coefficients=[2.593984 1.822409 1.588775] kW
// ridge coefficients=[2.593984 1.822409 1.588775] objective=1.185128466 residual<=1e-8:true delta<=1e-7:true
// lbfgs coefficients=[2.593984 1.822409 1.588775] objective=1.185128466 residual<=1e-8:true delta<=1e-7:true
// lbfgs iterations=10 evaluations=11 skipped=0
// optimizer-regression: PASS
