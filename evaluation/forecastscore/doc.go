// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore implements exact paired binary probability scoring and
// reliability diagnostics for two frozen forecasts of the same binary event.
//
// # Scope and input law
//
// BinaryRow is an already aligned observation. Each validity flag belongs only
// to its own field; unavailable payloads are never inspected, even if they carry
// NaN or infinity. Validate every available probability in original row order,
// Model before Baseline, including rows whose event or other forecast is absent.
// Available probabilities must be finite and in [0,1], including either sign of
// zero. ScoreBinary requires an explicit bin count in [1, MaxBins]. The caller
// supplies the reference, event identity, horizon, source version and issue/label
// provenance; this batch operation neither joins records nor fits models.
//
// # Coverage, definition and ownership
//
// Result counts all scheduled rows, independent forecast and target availability,
// both forecast-target intersections and the full three-way intersection. Only
// that full intersection contributes to Events, Observed, both reports and Gain.
// Included preserves the original row index. In a successful result, Defined is
// equivalent to Paired > 0; both histograms have the requested length and their
// counts each sum to Paired and their event counts each sum to Events. The
// two forecast-target intersections cannot exceed the corresponding marginal
// forecast count or Targets, and Paired cannot exceed either intersection.
// Empty bins are undefined even if their published
// fields equal zero; occupied bins with no events have a defined zero frequency.
// An empty common cohort is successful, with positive-zero metrics, non-nil
// Included and independent empty-bin histograms. IsNil checks pointer identity,
// not definition, validity or statistical sufficiency.
//
// # Exact numeric law
//
// For D=2^1074 each admitted binary64 probability p has an exact integer P=pD.
// Accumulate P, squared residuals (P-yD)^2 and per-bin probability sums exactly.
// The bin index is min(b-1, floor(P*b/D)); intervals are left-closed/right-open
// except the last includes one. The nearest binary64 to decimal 0.3 belongs to
// bin 2 when b=10; rounding the product in binary64 would wrongly select bin 3.
// For int widths at most 64 bits, a probability sum needs at most 1137 bits and
// a squared-residual sum 2211 bits. No populated big.Int is copied by value.
//
// With n=Paired, Brier is the squared sum divided by n*D^2; Gain is the signed
// baseline-minus-model difference of exact squared sums divided by n*D^2.
// Positive Gain favors Model. ECE is the sum over occupied bins of absolute
// differences between exact probability sums and event counts times D, divided
// by n*D. Mean, prevalence and per-bin means use their own exact numerators.
// Every published ratio rounds independently to nearest binary64, ties to even.
// Underflow is allowed; all published zeros have positive sign. Rounded Brier
// equality need not imply zero Gain, and rounded bin means cannot reconstruct ECE.
//
// # Admission and cancellation
//
// Failure priority is nil context (ErrNilContext), entry ctx.Err(), bin count
// (ErrBins), combined representable payload (ErrSize), then full preflight of
// available fields (ErrNaNInf before ErrProbability for that field). Row errors
// wrap their sentinel with the original index and field name. At later polls the
// original context error is returned. Check cancellation before allocation, at
// row indices 0,256,... in each pass, at bin indices 0,64,... on each side, and
// before publication. Any error returns Result{}; cancellation after the final
// successful poll cannot revoke the result. Typed-nil contexts with unusable
// methods are unsupported. Payload checks are not a system-memory guarantee.
//
// # Complexity and determinism
//
// With n scheduled rows and b bins per side, time is O(n+b) at fixed binary64/int
// width. With k=Paired and variable operand width W, the cost is
// O(n+k*M(W)+b*(W+R(W))), where M is wide multiplication and R includes
// rational reduction, division and rounding. Auxiliary state occupies O(b*W) bits
// plus bounded arithmetic scratch; detached output occupies O(n+b). The input
// is not sorted, copied wholesale or retained. Independent calls on stable input
// are concurrent-safe; mutation during a call is unsupported. Output Included
// and both Bins belong to the caller and do not share backing storage with other
// calls or each other. A shallow copy of a Result still shares its own slices.
//
// # Boundaries and AI-Hints
//
// Use walkforward for chronological admission and pairedloss for matched MAE;
// these are caller-side compositions, not forecastscore imports. Ranking,
// calibration fitting, significance, threshold selection, log-loss, continuous
// distributions, CRPS, pinball and financial decisions are outside this API.
// Compare coverage and original indices before comparing gains. Freeze a
// historical-frequency reference before test; separately replay a zero stress
// reference without widening the historical cohort. Low Brier on rare events
// does not establish ranking usefulness, and ECE is partition-dependent rather
// than a proper scoring rule. Pool disjoint periods with identical definitions
// by replaying original rows: weighted fold ECE can differ even with exact fold
// values because signed residuals cancel within a pooled bin before Abs. For
// nested partitions only, splitting an interval cannot decrease exact ECE by
// the triangle inequality; do not extend this law to arbitrary resolutions.
// Keep the partition, mask, target identity, reference and source version with
// archived reports; rounding published coordinates is not an aggregation ABI.
package forecastscore
