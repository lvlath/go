// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs implements deterministic limited-memory BFGS unconstrained
// minimization with strong Wolfe bisection line search.
//
// Domain: finite binary64 vectors, a fixed differentiable scalar objective,
// and its complete analytic gradient. Success certifies the computed infinity
// norm of the gradient, not a local or global minimum. Saddles can be stationary.
// Bound constraints, nonsmooth penalties, numerical differentiation, stochastic
// batches, scaling of observations and cross-run history are outside this package.
//
// Contracts: Plan is explicit; its zero value is invalid. The starting vector
// is copied. Each callback receives distinct temporary point and gradient
// buffers; every gradient coordinate is poisoned before evaluation. Callbacks
// must not mutate the point, retain either slice, panic, or change the objective.
// Cancellation is cooperative, polled at stage boundaries and at most every
// 1024 coordinates in long scans. Callback errors preserve their cause and any
// concurrent cancellation. No error publishes a partial result.
//
// Numeric policy: finite inputs include subnormals and both signs of zero.
// Dot products use coordinate-order Neumaier summation with exact rational
// fallback on range hazards. Other arithmetic checks representability before
// publication. Strong Wolfe uses the computed value and directional derivative.
// Bracket doubles from one; zoom bisects oriented endpoints without sorting.
//
// Resources: for dimension d and history capacity m, vector payload is bounded
// by 8*((2*m+8)*d+2*m) bytes. Callback, input, later copies, runtime overhead and
// exact rational workspace are separate. A step costs O((m+trials)*d) ordinary
// arithmetic plus objective calls and variable-precision fallback work.
// Independent calls own independent workspaces. Result vectors are detached;
// callers must synchronize their own writes to public diagnostic fields. IsNil
// classifies pointer presence; Point and Gradient separately reject uninitialized
// results, and each returns a detached length-d copy.
//
// AI-Hints: do not sort zoom endpoints, reverse either history pass independently,
// substitute defaults, skip gradient poisoning, or publish a rejected trial.
package lbfgs
