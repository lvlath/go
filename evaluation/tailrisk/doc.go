// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk computes exact empirical Value at Risk and Expected Shortfall
// for one equally weighted cohort of signed integer losses. It reports a precise
// order-statistic boundary and an exact average over a prescribed upper-tail mass,
// even when multiple observations share the boundary or no loss exceeds it.
//
// # Domain and units
//
// Positive loss means expense; negative loss means profit. Every int64, including
// MinInt64, MaxInt64 and zero, is valid. Use one common integer unit, one declared
// horizon and one admission policy per cohort. Closed position cycles and full
// capital periods are distinct observation types. The caller owns their definition,
// marking, currency, fee policy, provenance, cutoff and unresolved observations.
//
// # Mathematical and numeric laws
//
// Confidence Level is reduced to a/b with 0 < a < b. For n > 0, let r=ceil(n*a/b)
// be the one-based ascending rank, v its loss, m the number of losses strictly
// greater than v, c the count equal to v, and S the exact sum of strict losses.
// The tail mass T=n*(b-a) and boundary mass B=T-b*m count subobservations of
// size 1/b. Exact ES=(b*S+B*v)/T. Rank and integer cross-products establish
// 1<=r<=n, m<=n-r, m+c>=n-r+1, 0<=B<=b*c and min<=v<=exact ES<=max before rounding.
// VaR remains int64; masses and the reduced ES fraction are canonical decimal
// strings. ES is rounded once through big.Rat.Float64 (nearest-even); exact zero
// is +0. A rounded ES of 2^63 is valid for exact MaxInt64. Equivalent confidence
// fractions and permutations produce identical report fields and ES bits.
//
// # API and definition status
//
// Compute is the canonical facade. Compute95 and Compute99 explicitly select the
// 19/20 and 99/100 confidence levels while retaining all evidence. ComputeVaR and
// ComputeRoundedES project a scalar and Defined; they run the same complete kernel
// and discard audit witnesses. No implicit level, alternative quantile convention,
// float-based confidence input, or approximation policy is provided.
// Result.Defined identifies a nonempty admitted cohort. Empty success retains the
// reduced Level and no risk measurement; every error returns Result{}. IsNil checks
// only pointer presence and does not imply analytical definition or validity.
//
// # Errors, determinism and ownership
//
// Admission order is nil context (ErrNilContext), existing context error, invalid
// Level (ErrLevel), combined workspace size (ErrSize). Errors are wrapped by stage
// and classifiable with errors.Is; defensive invariant failures also clear the report.
// Broken typed-nil context implementations are outside the supported domain.
// Copy and exact scan poll every 256 elements; every merge pass polls every 256
// destination writes including tails. A poll also precedes formatting and the final
// publication boundary. Cancellation cannot publish a partial report and does not
// retroactively invalidate success after the final poll. No hard wall-clock limit
// is claimed. Independent calls may share read-only input; concurrent mutation
// of borrowed input is unsupported. Results retain neither buffers nor input.
//
// # Resources
//
// The combined payload guard n<=maxInt/16 precedes allocation of two int64 arrays.
// Bottom-up stable ascending merge uses left-first ties, bounded endpoints and
// guarded width doubling. Time is O(n log n) for n>=2, including the copy and
// exact linear scan, plus O(log b) level reduction. Space is 16n useful bytes plus
// bounded wide arithmetic, strings and allocator overhead (source excluded).
// Caller quotas and runtime allocation failure are outside the size contract.
//
// # Non-goals and AI-Hints
//
// This is a retrospective distribution estimate, not a forecast, EVT extrapolation,
// weighted scenario estimator, annualized risk, backtest, confidence interval or
// portfolio optimizer. Mathematical definition does not establish sample adequacy.
// Never average strict exceedances, drop unresolved outcomes without reporting them,
// negate MinInt64 in int64, sort via float64, or compare exact integer limits to
// rounded ES. For a pooled cohort, recompute from comparable original observations
// rather than averaging weekly VaR or ES. Keep risk-budget decisions outside the kernel.
package tailrisk
