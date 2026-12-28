// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic defines the statistical input, policy and detached result artifacts.
// This file fixes ownership, field invariants and pointer-presence semantics.
package logistic

// Data describes a row-major sample of one binary event.
// The caller owns the feature basis and admits only observations whose labels are known at the fit cutoff.
//
// Implementation:
//   - Check signed dimensions and resource limits before computing the required slice lengths.
//   - Validate labels then features per row in original order; Fit borrows both slices.
//
// Behavior highlights:
//   - Features exclude the intercept column. No missing value or nonbinary label is accepted.
//
// Inputs:
//   - Rows in 1..1,000,000; Cols in 1..4096; at most 16,777,216 feature cells.
//
// Returns:
//   - A shallow value descriptor; successful Fit retains neither slice.
//
// Errors:
//   - Fit classifies shape, resource, label and nonfinite failures before checking class counts.
//
// Determinism:
//   - X[i*Cols+j] belongs to label Y[i]; columns are never reordered.
//
// Complexity:
//   - Borrowed payload O(n*d+n); descriptor copy O(1), validation O(n*d).
//
// Notes:
//   - Concurrent mutation during Fit is unsupported. The zero Data is invalid.
//
// AI-Hints:
//   - Do not include a constant ones column, future outcome information or unavailable labels.
type Data struct {
	// Rows is the number of real observations and the sole loss denominator.
	// It must be positive and no greater than 1,000,000.
	Rows int
	// Cols is the number of feature coordinates, excluding the intercept.
	// It must be positive and no greater than 4096.
	Cols int
	// X contains Rows*Cols finite values, with consecutive rows in training feature order.
	// It is borrowed read-only for Fit and never retained by Model.
	X []float64
	// Y contains exactly Rows labels, each either zero or one for the same binary target.
	// It is borrowed read-only for Fit; unknown outcomes must be excluded before calling.
	Y []uint8
}

// Plan defines the complete explicit regularization policy in mean-loss units.
// It is a value configuration; neither a zero L2 nor an omitted solver profile changes the mathematics implicitly.
//
// Implementation:
//   - Validate both fields before inspecting the sample.
//   - Apply L2 to slopes and the balanced pseudo-observation only to the intercept.
//
// Behavior highlights:
//   - The zero Plan is invalid. Prior mass zero is valid only with both classes present.
//
// Inputs:
//   - L2 in [1e-12,1e6]; BalancedPriorMass in {0} or [1e-9,1e6].
//
// Returns:
//   - A copied policy with no reference fields or mutable callbacks.
//
// Errors:
//   - ErrInvalidPlan from Fit for nonfinite or out-of-domain fields.
//
// Determinism:
//   - Fixed statistical objective and solver profile for the same values.
//
// Complexity:
//   - Time and Space O(1) to copy and validate.
//
// Notes:
//   - These fields are not inverse regularization parameters from another library.
//
// AI-Hints:
//   - Do not divide the objective by Rows+BalancedPriorMass or regularize b.
type Plan struct {
	// L2 is the positive coefficient of ||w||²/2 after mean-loss normalization.
	// Its inclusive domain is [1e-12,1e6]; the intercept is excluded.
	L2 float64
	// BalancedPriorMass is the weight of a zero-feature pseudo-observation with mean label 1/2.
	// It is measured in equivalent real rows, not added to the denominator; zero disables it.
	BalancedPriorMass float64
}

// FitResult describes one verified stationary point and its training diagnostics.
// Every field refers to the same final coefficients; no partial result is returned after failure.
//
// Implementation:
//   - Verify the accepted objective and full gradient independently of the solver counters.
//   - Compute final margins in row order, then attach the immutable Model after cancellation checks.
//
// Behavior highlights:
//   - Initially stationary fits have Iterations=0 and Evaluations=1.
//   - SingleClass and StrictlySeparatedAtFit are mutually exclusive.
//
// Inputs:
//   - Construct through Fit; a zero value is not a successful fit artifact.
//
// Returns:
//   - Model owns the fitted vector; public diagnostics are scalar snapshots.
//
// Errors:
//   - Fit returns nil FitResult on any error; IsNil itself never returns an error.
//
// Determinism:
//   - Counters follow solver evaluation/acceptance order; margin diagnostics follow training row order.
//
// Complexity:
//   - O(d) retained model coordinates and O(1) diagnostic fields.
//
// Notes:
//   - Caller mutation of exported fields is not synchronized and cannot change private model coordinates.
//
// AI-Hints:
//   - Do not interpret the separation flag as held-out accuracy or count verification as a solver callback.
type FitResult struct {
	// Model is the immutable fitted predictor, non-nil on successful publication.
	// Its coefficients are detached from all caller and solver input buffers.
	Model *Model
	// Objective is the verified regularized mean cross-entropy in nats plus slope penalty.
	// Its normalization is by Rows, not Rows plus prior mass.
	Objective float64
	// GradientInf is the largest absolute coordinate of the verified analytic gradient.
	// It is finite, nonnegative, and at most 1e-8 in the supplied coordinates.
	GradientInf float64
	// MaxAbsLogit is the maximum absolute training-row logit at the published coefficients.
	// It is finite and is computed without probability rounding or clipping.
	MaxAbsLogit float64
	// Iterations counts accepted L-BFGS steps, excluding the initial point.
	// It lies between zero and 200, inclusive.
	Iterations int
	// Evaluations counts actual solver callback invocations including initialization.
	// Independent verification and diagnostic scans do not increment it.
	Evaluations int
	// Positives is the count of real labels equal to one.
	// Prior mass is not included in this count.
	Positives int
	// Rows is the count of real admitted training observations.
	// It is the exact denominator of the data and prior loss terms.
	Rows int
	// SingleClass reports that all real training labels were identical.
	// It can be true on success only with positive BalancedPriorMass.
	SingleClass bool
	// StrictlySeparatedAtFit reports strictly positive signed margins for every real row in a mixed sample.
	// False does not disprove the existence of another separating hyperplane.
	StrictlySeparatedAtFit bool
}

// Model owns immutable coefficients of a fitted affine binary predictor.
// Only successful Fit initializes its private vector; no training sample, preprocessing or solver state is retained.
//
// Implementation:
//   - Transfer detached coefficients after final verification.
//   - Predict reads the vector without modification; Coefficients creates a fresh deep copy.
//
// Behavior highlights:
//   - Nil and zero-value models are uninitialized; IsNil tests pointer presence only.
//
// Inputs:
//   - Obtain from a successful FitResult; supply inference features in its original column basis.
//
// Returns:
//   - Read-only prediction artifacts and independent coefficient copies.
//
// Errors:
//   - ErrNilModel for coefficient or prediction access on nil and zero-value receivers, after context admission.
//
// Determinism:
//   - Fixed intercept-first coordinate order throughout its lifetime.
//
// Complexity:
//   - O(d) retained storage, O(d) ordinary prediction or coefficient copy.
//
// Notes:
//   - Concurrent read-only calls are safe; refitting publishes a new Model.
//
// AI-Hints:
//   - Keep feature names, scaling parameters, cutoff and model version outside this type.
type Model struct {
	weights []float64 // Private intercept-first vector; immutable after successful Fit.
}

// PredictionResult preserves the finite logit separately from its rounded sigmoid probability.
// Saturation of Probability does not imply clipping of Logit.
//
// Implementation:
//   - Compute the shared affine predictor, then stable sigmoid and final cancellation check.
//
// Behavior highlights:
//   - Probability may equal zero or one after binary64 rounding even for finite logits.
//
// Inputs:
//   - Obtain from Predict with the original feature basis.
//
// Returns:
//   - Detached scalar values; nil on failure of Predict.
//
// Errors:
//   - IsNil never errors; prediction failure yields no result.
//
// Determinism:
//   - Follows the model's original coordinate order and numerical policy.
//
// Complexity:
//   - O(1) retained storage and pointer-presence check.
//
// Notes:
//   - Exported scalars are caller-mutable; the zero value is not proof of successful prediction.
//
// AI-Hints:
//   - Use Logit to compute extreme-score loss, not log(p/(1-p)) of a rounded probability.
type PredictionResult struct {
	// Logit is the finite affine predictor in natural log-odds units.
	// It is preserved without clipping, even if Probability saturates.
	Logit float64
	// Probability is the stable sigmoid of Logit, rounded to binary64 in [0,1].
	// It is not a calibrated guarantee of the event on unseen data.
	Probability float64
}

// IsNil reports whether the FitResult pointer is nil.
// It supports structural nilability without importing the graph domain.
//
// Implementation:
//   - Compare the pointer directly without dereferencing it.
//
// Behavior highlights:
//   - A non-nil zero-value result returns false.
//
// Inputs:
//   - r: any FitResult pointer, including typed nil.
//
// Returns:
//   - bool: true exactly for a nil pointer.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pointer presence only; no diagnostic field is inspected.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Nil-safe; does not establish model readiness or convergence.
//
// AI-Hints:
//   - Handle Fit errors before examining diagnostics.
func (r *FitResult) IsNil() bool {
	return r == nil
}

// IsNil reports whether the Model pointer is nil.
// An allocated zero model is still uninitialized, not nil.
//
// Implementation:
//   - Compare the pointer directly without reading coefficients.
//
// Behavior highlights:
//   - Typed-nil interfaces retain their nil-state semantics.
//
// Inputs:
//   - m: any Model pointer, including nil.
//
// Returns:
//   - bool: true exactly for a nil pointer.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pointer presence only; does not read mutable caller artifacts.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Nil-safe; does not check coefficient availability.
//
// AI-Hints:
//   - Use Predict or Coefficients to obtain ErrNilModel for an uninitialized receiver.
func (m *Model) IsNil() bool {
	return m == nil
}

// IsNil reports whether the PredictionResult pointer is nil.
// It does not interpret either of the exported numeric fields.
//
// Implementation:
//   - Compare the pointer directly without dereferencing it.
//
// Behavior highlights:
//   - An allocated zero-value result returns false.
//
// Inputs:
//   - r: any PredictionResult pointer, including nil.
//
// Returns:
//   - bool: true exactly for a nil pointer.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pointer presence only, irrespective of probability saturation.
//
// Complexity:
//   - Time O(1), Space O(1), no allocation.
//
// Notes:
//   - Nil-safe; does not certify probability validity.
//
// AI-Hints:
//   - An unsuccessful Predict returns nil, not a synthetic zero result.
func (r *PredictionResult) IsNil() bool {
	return r == nil
}

// Compile-time structural checks keep the shared nilability contract explicit
// without coupling this statistical package to the graph domain.
var (
	_ interface{ IsNil() bool } = (*FitResult)(nil)
	_ interface{ IsNil() bool } = (*PredictionResult)(nil)
	_ interface{ IsNil() bool } = (*Model)(nil)
)
