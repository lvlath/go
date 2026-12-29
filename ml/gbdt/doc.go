// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt implements deterministic histogram-based binary logistic gradient boosted trees.
//
// Domain and contract: Fit consumes a finite row-major sample with both binary
// classes, an explicit Plan and a usable non-nil context. Predict applies a fitted
// Model to the same feature basis. FitRows and the model prediction methods
// delegate to the canonical Fit and Predict boundaries without hidden defaults.
// FeatureCount, RoundCount and NodeCount read the immutable model; they do not
// rely on caller-owned diagnostics. The zero Model is invalid for prediction;
// zero prediction rows are valid. Results are complete or nil; cancellation preserves ctx.Err().
//
// # Numerical law
//
// The initial margin is log(n1/n0); both counts are strictly positive.
// Training-only observed quantile thresholds use one-based ceiling ranks,
// duplicate removal and maximum exclusion. Signed zero is canonicalized for
// thresholds. Equal feature values always take the left branch. Each boosting
// round uses g=p-y and h=p*(1-p), computed through independent sigmoid tails.
// The leaf is -G/(H+Lambda); split gain is half the sum of child G^2/(H+Lambda)
// minus half the parent score. Loss is unpenalized mean natural-log binary loss.
// No split is admitted unless its gain strictly exceeds MinGain and both children
// meet MinLeaf. Exact ties choose the first feature, then first threshold.
//
// # Determinism and ownership
//
// Determinism: original row order, separate compensated parent and bucket sums,
// increasing prefix and independent decreasing suffix, stable partition, preorder
// nodes, ascending rounds. No tolerance is used to rank candidates. Binary64
// underflow of a sigmoid tail beyond its representable domain is not clipping.
//
// Ownership: Fit borrows input only during the call; Model retains only private
// immutable trees and prediction parameters. Node returns a scalar copy; result
// slices belong to the caller. Independent read-only queries are concurrent-safe.
// Concurrent mutation of a borrowed input is unsupported. No locks are needed.
//
// # Admission, cancellation and resource bounds
//
// Fit checks nil context, existing cancellation, Plan, shape (including MinLeaf),
// budgets, every finite feature, all binary labels and class presence in that order.
// Predict checks context, model, shape, stored cell/byte budgets and every finite feature.
// Arithmetic failures return ErrNumeric; errors.Is classifies wrapped causes.
// Payload and worst-case node admission precede workspace allocation. Aggregate
// logical payload must also fit min(MaxInt, 2^40-1) bytes, a conservative portable
// ceiling below native Go 1.23 heap allocation bounds. Physical
// heap availability and allocator overhead are outside the resource guarantee.
// Cancellation is polled at phase boundaries, nodes and every 256 observations
// on long scans; one column sort is noninterruptible. No hard real-time guarantee.
//
// # Complexity and limits
//
// Complexity: n rows, d columns, T rounds, D depth, B bins: time
// O(d*n*log(n)+T*(n*d*D+2^D*d*B)), space O(nd+n+dB+T*2^D).
// Predict costs O(1+rows*(d+T*D)) including finite input admission and O(1+rows) output.
//
// Non-goals: multiclass, random subsampling, implicit missing-value handling,
// GPU, parallel split search, SHAP, serialization, test-based stopping or calibration.
// This is a greedy tree learner, not an exhaustive search over interactions.
//
// Example of misuse: changing a formerly constant feature may not alter any tree
// path, but the caller must assess the novel regime before acting on its prediction.
// For temporal evidence and executable scenarios see the package example tests.
//
// AI-Hints: never introduce test quantiles, parent-minus-left suffixes, epsilon
// tie-breaking, or p-1 for a positive label. Exclude immature labels upstream.
package gbdt
