// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal provides symmetric split conformal interval calibration for frozen regression bounds.
// It computes a nonnegative order statistic of calibration errors on a sample separate from training
// and expands both endpoints of future forecasts without inward rounding.
//
// # Domain and public carriers
//
// Fit and Apply are the canonical batch boundaries. Plan fixes the exact error
// fraction and row admission limit; Plan.Rank previews attainable ranks without
// data or allocations. Bounds represents a closed interval, with [p,p] denoting
// a point prediction. Example combines a previously issued forecast and its
// mature target. Calibration contains private scalar state; FitResult and
// IntervalResult expose detached diagnostics and intervals. ApplyOne and
// ApplyPoint project the canonical Apply result for a single prediction.
//
// # Mathematical and numerical contract
//
// For finite l<=u and finite target y, the score is max(0,l-y,y-u). Only the
// violated side is subtracted; interior and touching targets yield +0. Unlike
// signed conformalized quantile regression (CQR), the radius is never negative,
// so an already-wide base interval cannot shrink. No epsilon or interpolation
// is used. Alpha=Num/Den satisfies 0<Num<Den and may be unreduced. For admitted
// n in [1,MaxRowsLimit], k=ceil((n+1)*(Den-Num)/Den) is computed in uint64 by
// quotient and remainder. The product is below 2^63 and k fits a signed 32-bit int.
// Signed count admission and the checked uint64-to-int conversion are local to
// the same rank boundary. Finite-rank feasibility requires (n+1)*Num>=Den:
// the smallest sufficient count is ceil(Den/Num)-1, if within the plan limit.
// Plan.Rank previews this feasibility only; it does not check payload bytes,
// numeric score representability, exchangeability or statistical adequacy.
//
// A finite radius is the k-th smallest outward-rounded score, with exact counts
// Below<Rank<=Below+Equal. At Rank=Count+1, Fit succeeds with Finite=false,
// inactive Radius=+0, Below=Count, Equal=0 and a valid model. Apply still admits
// every prediction, then returns Count and nil Intervals; it does not substitute
// the maximum score or pretend zero error. A finite empty batch has non-nil empty
// Intervals. Both endpoints are inclusive; At distinguishes [0,0] from absence.
//
// Positive scores and endpoints use the prescribed binary64 TwoSum residual in
// round-to-nearest arithmetic. If the rounded sum is inward, a single directed
// Nextafter gives the nearest outer representable value. Exact and already outward
// sums take no extra step. Any non-finite intermediate or directed result causes
// ErrNumeric, even if a different summation algorithm might have succeeded.
// Negative zero is canonicalized on numeric publication; subnormals are preserved.
//
// # Statistical scope
//
// When calibration and future scores are exchangeable for the same fixed
// prediction rule, the attainable order statistic gives marginal coverage at
// least 1-alpha, with ties or outward rounding potentially conservative. The
// theorem does not promise conditional, selected-subgroup or calendar-week
// coverage, and a temporal split alone does not establish exchangeability.
// The mathematical infinite-radius case is exposed as abstention, not a finite
// interval. No guarantee is made by a failed numerical call or for a selected
// subset of successful operational decisions. Monitor shift and eligibility
// explicitly; do not tune the error fraction using the evaluation cohort.
//
// # Admission, ownership and resources
//
// Fit checks nil context, context error, plan, nonempty count and row limit,
// computes the exact rank, checks scratch bytes, then validates every row's
// bounds and target before computing scores. Apply checks
// context, model, budget and all bounds before expanding any endpoint. Errors
// preserve sentinel identity through errors.Is and row indices without row data.
// All failures return nil results; cancellation is observed at phase boundaries,
// indices 0,256,... in each pass, before and after the non-interruptible sort,
// and immediately before publication. A context implementation with unusable
// methods (including an unusable typed nil) is outside the supported domain.
//
// Inputs are borrowed only during calls; concurrent caller mutation is unsupported.
// Models have value-only private fields and can be copied or read concurrently.
// Results own their buffers; independent calls do not alias. Result diagnostics
// are not model storage. Fit takes O(n log n) time and O(n) scratch (8n payload
// bytes) plus O(1) retained state. Apply takes O(m) time and O(m) output (16m
// payload bytes) when finite, or O(1) storage when unavailable. Byte admission
// checks representability, not heap availability or allocator overhead.
//
// # Non-goals and AI-Hints
//
// Regression fitting, model/version identity, temporal admission, missing-label
// policy, persistence, online alpha adaptation, signed CQR and business/risk
// decisions belong outside this package. Replay Fit on the immutable calibration
// cohort to reproduce the state. Never refit on future outcomes, narrow an interval
// with a signed score, replace an unavailable rank by the maximum, or discard the
// availability boolean when applying a model. No graph or matrix dependency is
// required for these scalar operations.
package conformal
