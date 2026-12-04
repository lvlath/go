// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum implements correctly rounded, two-sided tabular cumulative sum
// change detection with fixed baseline, causal events and transactional continuation.
//
// # Scope and non-goals
//
// Options defines a finite baseline and dimensionless reference/decision thresholds.
// Analyze returns a Result with Events and Final; Detect projects only Events.
// Stream accepts individual observations with Push or atomic chunks with PushBatch. Event
// reports the crossing at the current index, not the unknown onset of a change.
// AnalyzeStandardized explicitly selects Center=0 and Scale=1 for caller-standardized data.
// The package does not fit a baseline, infer sessions, impute data, estimate
// confidence, detect arbitrary distributional changes or make trading decisions.
//
// # Numerical contract (version 1)
//
// Compute z = RN64((x-Center)/Scale) once, then candidates
// p = max(0,RN64(P+z-Allowance)) and n = max(0,RN64(N-z-Allowance)).
// RN64 rounds the complete exact expression to nearest binary64, ties to even.
// Fast paths require an exact intermediate; fixed-width integer arithmetic
// handles cancellation, overflow and half-way boundaries without heap allocation.
// Non-finite admitted inputs and infinite rounded positive candidates are errors;
// clipped negative overflow is not an error. Subnormals are valid; zeros are +0.
// A crossing uses >= Threshold, tests Up before Down and resets both sums.
// Rounding occurs at each specified boundary, not once over the entire history.
//
// # Shape, causality and errors
//
// A nil mask admits every row. Other masks must match input length. Gaps consume
// an index, ignore payload and reset both sums. There is no warmup beyond the
// first valid observation. Index order is publication order. Fresh batch admission
// checks context, options, shape, then scans rows in order. PushBatch checks
// context, receiver, then shape. Batch calls poll context every 256 rows and
// before publication. On failure Detect returns nil events; Analyze and PushBatch
// return nil Result. Successful silence has a non-nil empty event slice. Errors
// are classified with errors.Is. Push and PushBatch leave committed state untouched
// on error; an exhausted int64 counter rejects even a gap. An empty chunk at
// that index succeeds because it consumes no slots.
//
// # Ownership and continuation
//
// Inputs are read-only and not retained. Events are caller-owned. Stream has no
// locks and one owner; independent streams and fresh batch calls are concurrent-safe
// with immutable inputs. Snapshot is a strict value copy under that ownership
// rule. Push, PushBatch and Restore are transactional, not concurrent synchronization.
// PushBatch commits only after the entire chunk succeeds and does not publish partial alarms.
// NewFromState validates a self-contained trusted snapshot; Restore additionally
// requires matching constructor options. Both enforce structural bounds and accept
// both sums positive. Nil/unconfigured mutation returns ErrInput; Snapshot
// returns zero State. A snapshot is not authentication of input history.
//
// # Complexity and AI-Hints
//
// Push is O(1) time and workspace for binary64 (zero heap allocations on success);
// Analyze, Detect and PushBatch are O(n) time and O(e+1) space for e events.
// Result.Clone copies event storage; Result.IsNil is safe on a typed nil.
// No global mutable state.
// Do not replace the exact ternary expression with two rounded additions, carry
// hidden compensation between steps, backdate events, compact gaps or fit the
// baseline on holdout data. Persist exact floats and caller-owned source metadata.
package cusum
