// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements L2-regularized binary logistic regression with balanced prior anchoring.
// It fits one finite probability model for a caller-prepared, row-major sample of a single binary target.
//
// # Statistical laws
//
// For n real rows, z_i=b+x_i^T*w and binary loss ell(z,y)=softplus((1-2*y)*z),
// the objective is J=(sum(ell)+a*ell(b,1/2))/n+lambda*||w||^2/2.
// The balanced prior mass a contributes zero-feature pseudo-observations with mean label one half.
// The denominator is always n, never n+a; b is present and never L2-penalized.
// With zero prior and a single observed class, Fit returns ErrSingleClass; a positive prior
// anchors the intercept and preserves the SingleClass diagnostic. The initial intercept is
// log(k+a/2)-log(n-k+a/2), where k is the number of real positive labels.
//
// # Boundaries and numeric policy
//
// The caller owns feature names/order, causal label admission, scaling, missing-data masks and
// decision thresholds. Fit does not learn preprocessing or perform post-fit calibration, threshold
// selection, feature selection, multiclass regression, statistical inference or online updates.
// X must contain finite features without an intercept column, n in 1..1,000,000, d in 1..4096,
// and at most 16,777,216 cells; Y must contain n binary labels. The zero Plan is invalid.
// Row-major Neumaier reductions and an unclipped stable sigmoid are shared by Fit and Predict.
// Positive-label derivatives use -sigmoid(-z), not sigmoid(z)-1. Dangerous scalar arithmetic
// is replayed over binary64 operands with rational arithmetic; transcendental terms use math.
// Wide intermediates alone do not imply failure. A required unrepresentable scalar returns ErrNumeric.
// Probabilities may round to zero or one; a finite logit remains available separately.
//
// # API, ownership and errors
//
// Fit is canonical; FitL2 selects an explicit zero prior. Predict returns both logit and probability;
// PredictProbability is a projection that discards the logit. Neither wrapper changes the kernel.
// Context, policy, shape/resources, lengths, per-row label/features and class count are validated in order.
// L2 belongs to [1e-12,1e6]; prior mass belongs to {0} or [1e-9,1e6].
// ErrLabel and ErrNaNInf therefore take precedence over ErrSingleClass.
// The fixed L-BFGS profile has History=8, MaxIterations=200, MaxEvaluations=2001,
// MaxTrials=40, GradInfTol=1e-8 (inclusive), C1=1e-4, C2=0.9 and MaxStep=64.
// Only optim/lbfgs is a direct algorithm dependency; feature preparation and scoring
// are separate caller-side data flows, not required imports.
// The accepted objective and every gradient coordinate are independently recomputed before diagnostics
// and publication, without increasing the reported solver callback count. Solver failures preserve
// ErrSolver and the underlying errors.Is chain. All failed operations return no result artifact.
// Fit borrows X and Y only for the call; Model owns detached immutable coefficients, shared safely
// for concurrent reads. Coefficients returns a fresh deep copy. IsNil checks pointer presence,
// not initialization: nil and zero Model access returns ErrNilModel after context admission.
// Cancellation is cooperative at boundaries and at most every 1024 elements within numerical scans.
// An already canceled context takes precedence over an invalid plan or receiver.
// Public result fields are caller-owned diagnostics; concurrent writes to those fields
// are not synchronized by the model. A failed fit does not alter an earlier successful model.
//
// # Complexity
//
// Ordinary fit time is O(E*n*d+I*m*d+n*d), with E actual solver evaluations, I accepted steps,
// m=8 history, and a fixed candidate budget per search. Workspace is O((m+1)*d), excluding borrowed
// input and variable-precision replay scratch. Exact replay processes only affected scalars and
// visits each row once per replay, without forming a dense Hessian. Predict is O(d) ordinary time
// and O(1) ordinary scratch; Coefficients is O(d) time and space including its copy.
//
// # AI-Hints
//
// Never change the denominator to n+a, penalize b, subtract one from a rounded sigmoid,
// or silently replace a rejected single-class fit with probability 0.5. Fit preprocessing only
// on admitted historical rows and reuse it for inference. A training separation flag is not
// held-out calibration evidence; preserve the last separately validated model on solver failure.
package logistic
