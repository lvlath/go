// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore implements exact paired binary probability scoring and
// reliability diagnostics for two frozen forecasts of the same binary event.
//
// # Domain and contract
//
// BinaryRow describes an already aligned opportunity. Each validity flag belongs
// exclusively to its own field. ScoreBinary validates every available probability
// in original row order (Model before Baseline), even if the other forecast or
// event is unavailable. Unavailable payloads are never inspected. Only finite
// probabilities in [0,1] are admitted; both signs of zero are valid.
//
// Result preserves independent availability counts and the original-index common
// mask. Both reports, event prevalence and gain use exactly that common cohort.
// An empty cohort is successful but undefined, with positive-zero metrics,
// non-nil Included and two independent histograms of the requested length.
// An occupied bin with no events is defined. Bins are ordered from low to high
// probability, with half-open intervals except that the last includes one.
//
// # Numeric law
//
// Every admitted binary64 probability is an integer P on the grid D=2^1074.
// Accumulate P, squared residuals (P-yD)^2, and per-bin probability sums exactly.
// Bin membership is min(b-1, floor(P*b/D)), not a floating-point product.
// Brier is the squared sum divided by n*D^2. Gain is the signed difference of
// baseline and model squared sums divided by n*D^2. ECE sums absolute differences
// between each bin's probability sum and its event count times D, then divides
// by n*D. Every published ratio rounds independently to nearest binary64, ties
// to even. All published zeros have positive sign, including underflowed gain.
//
// # Admission, resources and ownership
//
// Nil context, existing cancellation, bin count, representable payload size,
// full row validation, accumulation and publication are ordered stages. Context
// is checked before allocation, at row indices 0,256,... in both passes, at bin
// indices 0,64,... in each finalization, and before publication. Errors preserve
// errors.Is identity; no partial result escapes. Typed-nil contexts with unusable
// methods and concurrent mutation of input rows are outside the contract.
// Time is O(n+b) at fixed binary64/int width; with variable width W, account for
// exact multiplication and rational reduction/division. Auxiliary space is
// O(b*W) bits, output O(n+b). Size checks admit representable payloads, not system
// heap availability. No sorting, hidden model fitting, shared mutable workspace,
// or input retention occurs. Independent calls on stable input are concurrent-safe.
// Output slices belong to the caller and do not alias each other; shallow copies
// of a Result still share its slices.
//
// # Boundaries and AI-Hints
//
// Alignment, issue/label provenance, causal admission, calibration fitting,
// ranking, threshold choice, uncertainty estimation and financial decisions
// belong to the caller or other packages. No automatic baseline, log-loss,
// CRPS, pinball or calibration model is supplied.
// Never compare gains across changing common masks as if cohorts were identical.
// Freeze a historical-frequency baseline before the evaluation period and also
// audit against a zero-probability stress baseline on the same cohort. Low Brier
// on rare events is not evidence of ranking skill; zero ECE does not imply equal
// Brier. Replay original rows to pool periods; do not average rounded reports.
package forecastscore
