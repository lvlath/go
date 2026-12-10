// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss evaluates two scalar forecasts on the same admitted observations.
// It preserves exact absolute-loss sums, independent availability and original row
// identity until each requested public numeric field is rounded. The contract is
// version 1; exact continuation uses the portable PLL1 wire grammar.
//
// # Domain, scope and non-goals
//
// Row carries a matured target, candidate prediction and baseline prediction in
// identical units and horizon, with independent availability flags. Score and
// ScoreRows return a detached Result including the original-index trace. The
// explicit ScoreZeroBaseline facade supplies a valid numeric zero at every slot.
// Summarize and SummarizeRows return only Summary and never allocate a trace.
// Accumulator accepts one Row or a transactional AddRows chunk and merges
// compatible disjoint folds without retaining input history.
//
// There is no calendar, implicit time join, target maturity detection, warmup,
// missing-value imputation, fit, trading policy, weighting option, hypothesis
// test or confidence interval. The caller establishes a common observation key,
// label availability, model identity, evaluation cutoff and target units before
// invoking any facade. A forecast-quality score is not realized PnL or execution.
//
// # Shape, availability and numeric law
//
// Columns have equal length. Nil masks mean full availability; any non-nil mask
// has exactly the column length, including for an empty batch. Valid components
// must be finite even on an unpaired row. Invalid components do not participate
// in validation or arithmetic. Scheduled counts all rows; individual counts
// track their own flags. Both losses and Gain use the three-way intersection.
// Coverage is PairedCount/ActualCount, defined only when ActualCount>0. LossDefined
// is true only when PairedCount>0. Undefined numbers and rounded zeros are +0.
// Positive Gain favors the model, but does not imply significance or future skill.
// Empty successful trace results have two non-nil empty slices.
//
// Each finite binary64 is an integer multiple of 2^-1074. A single absolute loss
// occupies at most 2099 bits; multiplying by at most MaxUint64 rows requires
// 2163 bits. Two 34-limb unsigned arrays store exact sums. Absolute differences,
// signed loss differences and sums are computed without floating subtraction.
// Publication uses integer quotient/remainder and guard/sticky/parity decisions
// for one nearest-even binary64 rounding of each requested field. An exact value
// just above MaxFloat64 may round finite; ErrRange means the published value
// would round infinite, not that an intermediate magnitude exceeded MaxFloat64.
// Score can fail at RowDelta[i] while Summary or Summarize succeeds on the same
// input. Add and AddRows do not round any loss; even an unpublished wide state
// can be checkpointed and later become publishable after more rows.
//
// # Error precedence and transactions
//
// For batch facades: nil context, ctx.Err, shape where applicable, trace payload
// size only for trace requests, then the first failing row in ascending order.
// Within a row validate actual, model, baseline, then count capacity, then
// requested RowDelta range. Poll context before each 256-slot block (including
// index zero), before summary and immediately before returning success. A
// cancellation after the last poll cannot revoke a completed result. Any failure
// returns Result{} with nil traces or Summary{}. A usable non-nil context is
// required; arbitrary broken or typed-nil custom contexts are outside the domain.
// Add admits receiver, components and capacity before mutation. AddRows admits
// context then receiver, scans a private value copy, and polls before one commit.
// Merge admits distinct non-nil owners and count capacity before exact addition.
// Use errors.Is with ErrInput, ErrShape, ErrValue, ErrRange, ErrState or context
// errors; never use diagnostic message text as the classification protocol.
//
// # Ownership, determinism and checkpointing
//
// Independent calls on stable read-only inputs may run concurrently. There is no
// retained input memory. Result slices are caller-owned; shallow Result copies
// alias them. Result.IsNil is a pointer test, not validity. Accumulator zero value
// is ready; copying the value detaches its fixed state. Use one mutable owner;
// concurrent access involving mutation requires caller synchronization. Exact
// integer addition makes Summary and PLL1 bytes order and partition invariant for
// the same admitted multiset within capacity; traces retain input order. Merge
// does not detect repeated identities, mixed target versions or unit mismatches.
// PLL1 is 586 bytes: ASCII magic, five big-endian uint64 counts and two 271-byte
// unsigned sums. Restore checks exact length, magic, marginal feasibility, high
// padding and P*2*MaxFloat64 in dyadic units before replacing the receiver.
// The frame is not authentication: persist source revision, target identity,
// disjoint fold/cursor and integrity metadata externally. A rejected Add,
// AddRows, Merge or UnmarshalBinary changes no committed numeric state.
//
// # Complexity and composition
//
// For W=34 fixed words, Score/ScoreRows/ScoreZeroBaseline take O(n*W) time,
// O(n+W) space and two detached output slices (9*n raw payload bytes).
// Summarize/SummarizeRows/AddRows take O((n+1)*W) time, O(W) workspace;
// Add/Merge/Summary/checkpoint operations take O(W) time and bounded storage.
// No dynamic numeric buffers, graph or dense matrix dependencies are needed.
// The v10 caller owns aligned matured labels and published historical artifacts;
// compare new evaluations with exact Gain without rewriting old reports. Pass
// RowDelta and Paired to caller-side block bootstrap by fold, preserving gaps.
// Resampling rounded row values is a different numeric surface from exact Gain.
// Do not infer confidence in an individual forecast from a mean-loss interval.
//
// AI-Hints:
//   - Never derive Gain from rounded MAEs or rounded RowDelta.
//   - Keep independent masks even outside the paired cohort; missing is not zero.
//   - Select a summary-only facade explicitly; never silently drop a failed trace.
//   - Retry an entire rejected chunk and coordinate the external durable cursor.
//   - Do not reconstruct or authenticate PLL1 from rounded public metrics.
package pairedloss
