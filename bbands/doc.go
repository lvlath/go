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
// explicitly selects P=20, DDOF=0, k=2. Compute does not apply implicit defaults. Period is
// a count, not a calendar interval. The caller validates chronology, missing
// bars and historical availability. EMA, ATR, trading signals, interpolation,
// streaming state and profitability guarantees are outside this batch API.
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
//
// # Numeric policy and execution
//
// Inputs and multiplier are exact represented binary64 values. Centered
// integer numerators on a dyadic lattice preserve all input bits; a bounded
// compact representation and arbitrary-width representation implement the
// same two-pass formula. Integer square-root enclosures and outward-rounded
// intervals certify final nearest-even binary64 values. Ambiguous cells use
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
// result. Polling occurs during validation and both numerical passes at most
// 1024 observations apart, and immediately before final publication.
//
// Results are detached, caller-owned and mutable. There is no global mutable
// workspace. Independent calls may share immutable input; simultaneous input
// mutation is unsupported. Result.IsNil checks typed nil safely.
//
// # Complexity and determinism
//
// Time O(n + max(0,n-P+1)*P) bounded-width arithmetic operations; result
// memory O(n), scratch O(1) for fixed binary64 and Go int widths (the wide
// integer representation has bounded bit length, not a fixed byte allocation).
// Exact comparisons and big-integer arithmetic have a higher constant cost.
// Allocation checks cover slice payload integer arithmetic, not OS exhaustion.
// Each window and each pass visits observations in increasing index order.
// There is no rolling eviction recurrence or O(n) speed claim.
//
// # AI-Hints
//
// Never derive width from displayed Upper-Lower, test dispersion using rounded
// standard deviation, or use rounded Middle's sign for Bandwidth readiness.
// Never clamp PercentB, omit validation of warmup data, or publish a partial
// result on overflow/cancellation. DDOF is explicit, not a default switch.
package bbands
