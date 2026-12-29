// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk computes exact empirical Value at Risk and Expected Shortfall
// for one equally weighted cohort of signed integer losses.
//
// Positive loss means expense; negative loss means profit. All int64 values are
// admitted. Confidence is a reduced rational a/b with 0 < a < b. The ascending
// rank is ceil(n*a/b); v is its loss, m counts strictly worse losses, c counts
// ties, and S sums strictly worse losses. T=n*(b-a), B=T-b*m and
// ES=(b*S+B*v)/T. Both masses are integer counts of 1/b observation units.
// Exact bounds are checked before the single nearest-even binary64 rounding.
//
// Empty input is undefined, not measured zero. Every error clears the result.
// Admission order is nil context, cancellation, level, size. Context is polled
// before each 256-element copy chunk, every 256 merge writes and scan elements,
// before formatting and before publication. No hard wall-clock bound is claimed.
// Two private arrays use 16n payload bytes; stable ascending merges take
// O(n log n) time. Wide arithmetic is bounded on fixed Go architectures.
// Inputs remain unchanged and are not retained; independent calls are safe.
//
// Scope excludes weighted scenarios, EVT, extrapolation, annualization,
// confidence intervals, portfolio optimization and risk-budget decisions.
// Closed cycles and full capital periods are separate cohorts.
//
// AI-Hints: never average only strict exceedances, negate MinInt64 in int64,
// sort via float64, or compare exact integer bounds after rounding ES.
package tailrisk
