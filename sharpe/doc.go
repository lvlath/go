// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe computes correctly rounded excess-return Sharpe ratios for
// caller-admitted, matched per-period simple returns and risk-free returns.
// It exposes a stateless batch contract for reproducible portfolio evaluation,
// not a trading strategy, a calendar engine or a statistical release decision.
//
// # Domain and explicit policies
//
// Both slices contain finite binary64 fractions (0.01 means 1%) for the same
// ordered periods and must have equal lengths. All finite signed operands are
// accepted, including returns below -1; economic admissibility is external.
// Nil and empty are equivalent at length zero, but a missing nonempty counterpart
// is ErrShape. No implicit zero rate, annual rate conversion, gap filling, sorting
// or resampling is performed. The caller owns the grid, fees and as-of provenance.
// Options.DDOF selects divisor n (DDOFPopulation) or n-1 (DDOFSample).
// Options.PeriodsPerYear is a finite nonnegative K; zero (including negative zero)
// disables annualization. Options{} is population variance without annualization.
// Compute is canonical; ComputeDefault, ComputePopulation and ComputeSample only
// assemble those policies and return the same complete artifact and error.
//
// # Numerical contract
//
// For exact excess e[i]=r[i]-rf[i], Sharpe is mean(e)/sqrt(M2/(n-DDOF)),
// where M2=sum((e[i]-mean(e))^2). Each finite binary64 value is an integer times
// 2^-1074. The kernel uses this common scale and centers exact integer differences
// at the first excess, accumulating exact first and second centered moments.
// No excess, mean or standard deviation is rounded before forming the exact
// rational squared ratio. Integer quotient, floor square root and exact squared
// midpoint comparison round that ratio directly to binary64, nearest-even.
// Exact magnitudes above math.MaxFloat64 fail even when rounding could yield a
// finite number; intermediate wide quantities alone are not an error. Rounded-to-zero
// values are canonical +0. Annualized is independently rounded from the exact
// ratio times sqrt(K), never from the already rounded Value. Record
// AnnualizationIIDScaling ("iid_scaling_assumed") with K and DDOF in external
// evaluation metadata. Square-root scaling is a convention, not an autocorrelation
// correction, a compound return estimate or a proof of independent observations.
//
// # Result, readiness and error law
//
// Count equals the full admitted length on success. Fewer than two pairs return
// ReasonInsufficient, regardless of DDOF. Exact zero centered variance for n>=2
// returns ReasonZeroVariance. Both are non-nil Result, nil error, +0 payloads and
// false validity flags. Defined ratios have Valid=true and an empty Reason, even
// when Value=0. AnnualizedValid is true exactly when a defined result requested K>0.
// Check error before flags: every failure returns nil Result, never a partial score.
// Validation precedence is nil/canceled context, options, shape, ascending finite
// pairs (return before funding), then analytical classification and output range.
// Use errors.Is for ErrNilContext, ErrInvalidOption, ErrShape, ErrNonFinite,
// ErrOverflow and context errors. Cancellation is polled at index zero and every
// 1024 pairs, with a final check before publication. Concurrent cancellation and
// an input error after admission are resolved by the first observed failure.
//
// # Determinism, ownership and complexity
//
// The scan is ascending by input index; exact moments and nearest-even rounding
// make the mathematical result permutation invariant for paired permutations.
// Inputs are read-only and never retained. Results contain only detached scalars
// and immutable strings; a value copy is sufficient for independent ownership.
// Independent calls may run concurrently on stable inputs; concurrent mutation is
// unsupported. IsNil implements core.Nilable structurally without a graph import;
// it reports pointer presence, not the analytical status of the result.
// Time is O(n) bounded-width arithmetic operations in one input pass; auxiliary
// workspace is O(1) on a fixed binary64/machine-int platform, not allocation-free.
// Exact coefficients have at most 2098 bits, exact excess at most 2099 bits,
// centered deltas at most 2100 bits; sum/squares widths add O(log n) count bits.
// Big-integer products, division, rational reduction and sqrt have bit-dependent
// cost. The kernel stores no per-observation array and no global mutable state.
//
// # Scope and AI-Hints
//
//   - Supply actual aligned period returns; do not pass prices, annual rate quotes,
//     a nil risk-free slice for a nonempty batch, or rounded excess differences.
//   - Inspect Valid and AnnualizedValid before consuming payloads. Never rank an
//     undefined score or treat a non-nil Result as proof of a defined ratio.
//   - Use K=0 when a sampling/serial-dependence convention is not justified.
//     Compare only like horizons, currencies, rate policies and estimator options.
//   - A full-window result is retrospective; do not broadcast it into earlier
//     decisions. Pair with caller-side drawdown/NAV and dependence diagnostics.
//   - No State, Stream, Snapshot, HAC, PSR, DSR, confidence interval, allocation
//     policy, execution, leverage, calendar or profitability guarantee is provided.
package sharpe
