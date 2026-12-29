// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman implements causal discrete linear state-space filtering with Joseph covariance updates.
// It accepts a completed posterior and a contiguous, explicitly parameterized frame.
//
// # Domain and assumptions
//
// The transition is x^-=F*x+Shift and P^-=(F*P)*Fᵀ+G*Gᵀ. Process and
// observation errors are zero mean and mutually uncorrelated, with the caller's
// declared covariances. Conditional moments are exact mathematical Kalman
// moments under the linear Gaussian model; otherwise interpret the estimator
// under the corresponding linear minimum mean-square error assumptions.
// The available observation subspace uses v=Z_o-H_o*x^-, U=P^-*H_oᵀ and
// S=H_o*U+R_o. One Cholesky solve of S*Kᵀ=Uᵀ yields K. The posterior covariance
// is (A*P^-)*Aᵀ+(K*R_o)*Kᵀ with A=I-K*H_o.
//
// # Public surface and observation law
//
// Start and Step are the canonical initialization and transition operations.
// StartScalar and StepScalar adapt explicit one-coordinate models to those same
// operations; Advance projects the posterior without skipping diagnostics or work.
// Result is canonical;
// The full R is validated before prediction even when k=0. With no observation,
// Prior and Posterior have equal contents, Updated=false, Condition1=0 and all four
// diagnostic slices nil. Otherwise Updated=true even when gain or innovation is zero.
//
// # Shape, numerical and error laws
//
// Full row-major storage is required: 1<=d<=64, 1<=p<=32, G is d-by-d.
// All numbers, including hidden Z, must be finite. The full R and every
// published covariance must pass matrix.FactorCholesky with zero tolerances.
// Rank-deficient process noise is valid, rank-deficient published covariance
// is not. No diagonal jitter or inverse is formed. An innovation condition
// estimate strictly above MaxCondition1 rejects the frame. Fixed ascending
// Neumaier dots detect range loss and restart affected expressions with exact
// rationals, rounded once at the required publication boundary. Finite
// subnormals are accepted subject to covariance admission by matrix.
// Symmetric outputs compute the lower triangle then mirror it exactly.
//
// Context and sequence checks precede shape, resource, finite and SPD checks.
// Errors preserve sentinel identity and dependency causes; every failure
// returns nil without changing the old state. Cancellation is polled in
// bounded scalar work (CancelStride), at dependency boundaries and before publication.
// An already cancelled context takes precedence over malformed state or frame data.
// ErrCovariance and ErrInnovation preserve dependency causes via errors.Is;
// matrix.ErrOverflow additionally carries ErrNumeric. ErrCondition refers only to
// a successful innovation solve whose measured estimate exceeds MaxCondition1.
//
// # Ownership, causality and cost
//
// State is immutable through the public methods; independent Steps may share
// a read-only state. Input arrays must remain stable during a call. Result
// diagnostics and Snapshot arrays belong to the caller. No history is retained.
// Ordinary cost is O(d³+p³+d²k+dk²+k³) time, O(d²+p²+dk) float64 storage,
// where k is the observed channel count. Exact caches and matrix work are
// separately accounted. Own float64 payload is admitted against the ceiling
// 24*d²+12*p²+16*d*p+8*(d+p); native indices are counted separately for byte
// representability. This is not an RSS guarantee. The caller supplies availability clocks, model identity,
// units, checkpoint integrity and any time-dependent transition/noise parameters.
// IsNil is a pointer check, not state validation. Snapshot on an empty state and
// Prior/Posterior on an empty result return their respective sentinels. The caller
// must not overwrite a shared State value or mutate a borrowed Frame during a call.
//
// # Non-goals and AI-Hints
//
// No automatic Q/R fitting, RTS smoothing, EKF/UKF, automatic resets, outlier
// rejection or trading policy. A false mask is not a measured zero; full R
// remains mandatory. Do not reconstruct a failed covariance by adding epsilon.
// Never replace Joseph with a subtractive covariance update. A residual measured
// with a future BTC return is a later diagnostic, not an available beta update.
package kalman
