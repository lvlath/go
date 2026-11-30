// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands computes current-inclusive Bollinger Bands over finite binary64
// observations, with exact centered moments and independently rounded channels.
// It measures dispersion and position, not trading decisions or future prices.
//
// # Domain and non-goals
//
// Compute accepts ordered, signed observations with uniform units. ComputePopulation
// and ComputeSample select DDOF 0 and 1 without changing the kernel; ComputeClassic
// explicitly selects P=20, DDOF=0, k=2. Compute does not apply implicit defaults.
// Period is a count, not a calendar interval. Options{} is invalid: Period>=1, DDOF is 0
// or 1, Period>DDOF, and Multiplier is finite and strictly positive. The caller
// validates chronology, gaps, completed observations and as-of source revisions.
// EMA, ATR, prior-only extrema (donchian), trade execution, interpolation,
// Stream, Snapshot and profitability guarantees are outside this batch API.
//
// # Mathematical and result laws
//
// A full window of P observations has mean mu and variance
// sum((x-mu)^2)/(P-DDOF), where DDOF is 0 or 1 and P>DDOF. The three bands
// are mu, mu+k*sigma and mu-k*sigma. PercentB=1/2+(x-mu)/(2*k*sigma)
// is unclamped and defined only for strictly positive exact variance.
// Bandwidth=2*k*sigma/mu is defined only for strictly positive exact mean,
// including zero width. Ratios use neither rounded bands nor rounded variance.
//
// Every result slice has input length. Warmup (indices before P-1) and
// undefined derivative payloads are +0 with false masks. Valid refers only
// to the three bands. Zero-width or nonpositive-mean windows are not errors.
// A defined nonzero value may round to signed zero; exact zero is +0.
// Middle, Upper and Lower have the input unit; PercentB and Bandwidth are
// dimensionless fractions (Bandwidth 0.04 is 4%). A positive constant has valid
// zero Bandwidth but undefined PercentB; Period=1 with DDOF=0 obeys the same law.
// Published thresholds are binary64 comparisons, not exact-real predicates.
//
// # Numeric policy and execution
//
// Inputs and multiplier are exact represented binary64 values. Centered
// integer numerators on a dyadic lattice preserve all input bits; a bounded
// compact representation and arbitrary-width representation implement the
// same two-pass formula. Compact windows have at most 512 observations on a
// reversible local grid, |residual|<2^63 and a three-limb square accumulator.
// Signed residuals are converted to unsigned magnitudes after explicit range
// checks; wide windows use the universal 2^-1074 grid. Integer square-root
// enclosures and outward-rounded intervals certify final nearest-even binary64 values. Ambiguous cells use
// exact rational comparisons against binary64 midpoints. No raw-moment
// subtraction, epsilon, clamping or premature materialization is used.
// Exact defined outputs outside +/-MaxFloat64 are errors, including values
// that would otherwise round to a finite endpoint. Internal width or variance
// may exceed binary64. Outputs contain neither NaN nor infinity.
//
// # Errors, ownership and cancellation
//
// Compute validates context, options, then all input values in order. Nil and
// empty histories succeed with non-nil empty channels, after validation.
// Period>n is successful all-warmup, but does not bypass input validation.
// ErrNilContext, ErrInvalidOption, ErrNonFinite and ErrOverflow are classified
// with errors.Is. Cancellation returns ctx.Err(). Every error returns a nil
// result. Polling occurs during validation, at window boundaries, inside each
// wide pass and after bounded compact reduction, at most 1024 observations
// apart in those scans, and immediately before final publication. Concurrent
// cancellation and another failure after admission follow first-observed order.
//
// Results are detached, caller-owned and mutable. There is no global mutable
// workspace. Independent calls may share immutable input; simultaneous input
// mutation is unsupported. Result.IsNil checks typed nil safely; it does not
// check readiness or caller-modified slices. Each channel owns independent
// storage; copying Result by value copies only its slice headers. A successful
// prefix has identical numerical rows to the same prefix of a successful longer
// batch. A later invalid observation can nevertheless reject the entire batch.
//
// # Complexity and determinism
//
// Time O(n + max(0,n-P+1)*P) bounded-width arithmetic operations; result
// memory O(n) (43 bytes of raw slice payload per observation), scratch O(1)
// for fixed binary64 and Go int widths (the wide integer representation has bounded bit length, not a fixed byte allocation).
// Exact comparisons and big-integer arithmetic have a higher constant cost.
// Allocation checks cover slice payload integer arithmetic, not OS exhaustion.
// Each window and each pass visits observations in increasing index order.
// There is no rolling eviction recurrence. ComputeClassic is linear in n
// only because P is fixed at 20; arbitrary periods retain the stated cost.
// No allocation-free or hard real-time claim is made.
//
// # AI-Hints
//
// Never derive width from displayed Upper-Lower, test dispersion using rounded
// standard deviation, or use rounded Middle's sign for Bandwidth readiness.
// Never clamp PercentB, omit validation of warmup data, or publish a partial
// result on overflow/cancellation. DDOF is explicit, not a default switch.
// Do not replace exact magnitude extraction with a sign-bit mask, or infer
// future coverage from two standard deviations. Corrected observations require
// recomputing the affected windows using caller-admitted history.
package bbands
