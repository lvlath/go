// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic fits an exact weighted, nondecreasing binary calibration map.
// It separates the mathematical fit at observed score knots from the caller's
// explicit continuation between and beyond those knots.
//
// # Domain and non-goals
//
// Observation is a finite scalar score, binary label and positive integer count.
// For distinct ascending scores, Fit minimizes sum_i Count_i*(q[g(i)]-Label_i)^2
// subject to 0<=q[1]<=...<=q[K]<=1, where g(i) is the equal-score group.
// Positive weights make the fitted knot values unique. Block carries the exact
// sufficient statistics P (positive count) and T (total count); its mean is P/T.
// Rows counts input records, Knots counts unique scores, and Total counts outcomes.
// A one-class or single-plateau fit is valid. The package does not train features,
// infer direction, smooth, clip, extrapolate slopes, accept real weights, impute
// missing labels, select thresholds, update a model online or align event times.
//
// # Deterministic fit and numeric domain
//
// Fit checks context, cancellation, nonempty shape, one-million-row limit and
// representable payload bytes before reading rows or allocating work buffers.
// Per-row admission is Score, Label, Count, then remaining aggregate weight.
// Individual and total Count must be at most 2^53. A row failure carries its
// original zero-based index and supports errors.Is. No nonfinite score is admitted.
// Both signs of zero denote the same knot and published zero endpoints are +0;
// nonzero subnormals and all other finite coordinates are retained unchanged.
// Stable bottom-up merge sort orders indices by score then original row index.
// Equal scores are grouped before pushing to the PAVA stack. Merge when
// P_left*T_right >= P_right*T_left, comparing the exact high and low words of
// bits.Mul64. Equality is included so neighboring equal fractions become one
// maximal plateau. Distinct rational frequencies can round to the same float64.
// Final checks require ordered nonoverlapping boundaries, strictly increasing
// exact fractions and conservation of all four counters. Invalid internal state
// yields ErrInvariant rather than a partial or silently repaired fit.
//
// # Prediction and rounding
//
// Predict validates receiver, both explicit policies, then finite score and range.
// Inside inclusive [Low,High], both modes use the same rounded P/T and the same
// two block indices. In a strict gap both indices identify adjacent plateaus;
// StepLeft uses the left frequency, Linear evaluates the exact rational expression
// qL+(qR-qL)*(score-HighL)/(LowR-HighL) and rounds only the final probability.
// Even opposite MaxFloat64 endpoints cannot overflow in this path. Reject
// returns ErrOutOfRange beyond the fitted interval; Clamp returns the nearest
// endpoint frequency and Outside=true. No slope extension or clipping occurs.
// PredictLinear and PredictStepLeft are exact delegations with boundary explicit.
//
// # Ownership, cancellation and resource cost
//
// Fit borrows rows read-only until return; caller mutation during Fit is unsupported.
// It checks cancellation at phase boundaries and at most every 1024 processed
// positions or merges, then before publication. Any error returns nil. The model
// owns a compact B-element copy, not the n-capacity stack. Blocks copies scalar
// records; Predict returns caller-owned diagnostics. Concurrent reads are safe
// without locks. IsNil on either pointer result checks pointer presence only;
// Blocks/Predict reject both nil and uninitialized receivers with ErrNilResult.
// Fit takes O(n log n) time and O(n) workspace (two native index arrays, stack and
// compact copy; at most 112,000,000 payload bytes on 64-bit, excluding borrowed
// input and runtime overhead). Retained space is O(B). Blocks takes O(B) time and
// space; Predict takes O(log B) time plus bounded rational work for linear gaps,
// independent of training size beyond the search. Runtime OOM is not recoverable.
//
// # AI-Hints
//
// Never compare rounded frequencies in PAVA or compute a float64 gap width.
// Do not refit on the held-out cohort, or count repeated views of one event as
// independent observations. Freeze classifier, calibration map and prediction
// policies before scoring; record Outside even when Clamp returns a number.
// A contradictory outcome at probability zero or one has infinite strict log
// loss. Keep scoring, event provenance and decision policy outside this package.
package isotonic
