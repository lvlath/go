// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward implements causal admission for chronological train,
// calibration, and test splits. It separates the information available when
// issuing a forecast from the information needed to evaluate its outcome.
//
// # Domain and contract
//
// Split accepts one explicitly scheduled triple of nonempty, ordered half-open
// decision intervals. Gaps between them are embargoes; a gap may be empty.
// Every original Observation receives one Admission without sorting, filtering,
// resampling, grouping allocations, or inferring the cadence. Equal Issue
// coordinates share a role; their independently keyed rows may differ in readiness.
// All coordinates are exact signed int64 ticks on one caller-defined scale.
// Negative and zero timestamps are legal; no duration arithmetic is performed.
// The pair (Issue, Key) must strictly increase; key zero is allowed. False
// readiness flags require zero timestamps; true flags make zero a real time.
// HorizonEnd must be strictly after Issue, as must a ready LabelAt.
// FeaturesAt may be after Issue, in which case the forecast cannot be issued.
//
// A row is issuable iff it belongs to a decision period and all required inputs
// were available by Issue. Scoring also requires the predetermined exclusive
// risk endpoint and the final target availability to be at or before that same
// period's end. Equality assumes the outcome was committed before the next
// decision phase; applications with ambiguous ties must use logical ticks.
// An early outcome cannot shorten the risk endpoint. Embargoes cannot extend
// an earlier period's cutoff. Reason records the first applicable outcome, not
// a set of every failing gate. The full priority is documented by Admission.
//
// # Modes and exclusions
//
// There are no implicit defaults or configurable exceptions to admission.
// The caller supplies a fresh Window for expanding or rolling evaluations and
// owns scheduling, data provenance, feature computation, fitted transformations,
// model identity, target revisions, loss calculation and deployment policy.
// This package does not certify source availability or independence of samples,
// optimize schedules, fit models, or infer missing observations.
//
// # Composition and model lifecycle
//
// A caller can run Split on an issue-only snapshot with absent labels, freeze
// Role/CanIssue and the forecasts, then attach final target metadata in a new
// snapshot and run Split again. Only retrospective consumers read CanScore.
// Fit supervised parameters and transformations on Train/CanScore at TrainEnd;
// fit a calibrator on frozen Calibration forecasts with Calibration/CanScore at
// CalibrationEnd. At TestStart freeze both artifacts. Evaluate frozen Test
// forecasts using Test/CanScore and independent candidate and baseline masks.
// A later fold may train on an earlier test period only under a precommitted
// schedule and a new model identity; it must not rewrite old forecasts or pool
// duplicate target identities as independent evidence.
//
// The caller may obtain feature availability from timeseries/asof and validate
// a source grid with timeseries/series. These are separate data contracts, not
// imports. When evaluating with evaluation/pairedloss, retain all scheduled Test
// positions; make ActualValid depend on target admission and preserve independent
// forecast validity. Report issued, matured and paired counts against the original
// schedule. The paired-loss coverage denominator is not the schedule denominator.
//
// # Errors, resources and ownership
//
// Split rejects a nil context interface, existing cancellation, invalid interval
// structure, row limit and unrepresentable payload in that order. Every row,
// even outside the periods, is checked in input order for identity, hidden
// timestamps and temporal consistency. Row errors wrap their sentinel with a
// zero-based index; context errors preserve their cause. Use errors.Is.
// A typed-nil context with unusable methods is outside the contract.
// Cancellation is polled at entry, before each 256-row block of both passes,
// before result allocation and before publication. An earlier observed error is
// never replaced with later cancellation. No hard real-time guarantee is made.
// Every failure returns Result{}; nil or empty input succeeds with non-nil empty
// Rows if the configuration and context are valid.
// One validation pass precedes allocation; one classification pass fills the
// output. Time O(n), auxiliary space O(1), output payload 4n bytes on gc/386,
// gc/amd64 and gc/arm64. The maxInt/4 bound is representability, not a promise
// of available heap; MaxRows is the caller's explicit row budget.
// Inputs are borrowed read-only during the call; concurrent mutation is not
// supported. Independent calls on stable input are safe concurrently. Each
// successful result owns its buffer; copying a Result value aliases that buffer.
// IsNil checks pointer identity, never whether an operation succeeded.
//
// # AI-Hints
//
//   - At forecast issuance expose only Role and CanIssue. Never expose LabelReady,
//     LabelAt, CanScore or outcome-dependent Reason to the decision path.
//   - Keep HorizonEnd fixed before seeing any outcome; a fast stop is not a purge exemption.
//   - Never replace elapsed time by a row offset after removing missing observations.
//   - Retain original indices, independent forecast masks and explicit fold/gap boundaries
//     for comparative losses and block resampling. A compacted accepted slice is not a grid.
package walkforward
