// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv measures exact rolling realized variation and bipower variation
// on an externally scheduled regular grid of observed log returns.
// It exposes one canonical batch computation with independently rounded evidence.
//
// # Domain and units
//
// Observation describes a closed return interval (EndNS-CadenceNS, EndNS].
// The caller supplies the actual cadence, availability, instrument and session
// policy. LogReturn is the natural logarithm of the adjacent positive-price
// ratio in decimal fractions, not percent or basis points. Window counts
// consecutive returns (normally requiring Window+1 observed prices).
//
// # Mathematical law
//
// For a complete trailing window of W returns, let A=sum(r^2),
// C=sum(abs(r[j-1])*abs(r[j])) across its W-1 internal adjacent pairs,
// B=c*C and J=max(0,A-B), where c is exactly 0x1.921fb54442d18p+0.
// Variance, Volatility, Bipower and PositiveExcess publish A, sqrt(A), B
// and J independently. There is no centering, W/(W-1) correction, division
// by W, or annualization. B is not capped by A. PositiveExcess is an observed
// diagnostic, not a statistical jump test or an identified jump probability.
//
// # Grid and readiness
//
// Options requires CadenceNS>0 and Window>=2; its zero value is invalid.
// The first EndNS is at least CadenceNS. Every later endpoint is strictly
// increasing with exactly that positive difference, including gaps and resets.
// The grid need not align to a global epoch. An invalid observation ignores its
// payload entirely and clears history; Reset clears history before the row.
// Gap has Count=0, Warmup has 1<=Count<Window and Ready has Count=Window.
// Gap and Warmup publish positive zeros, whereas a Ready zero is a measurement.
//
// # Numeric and error policy
//
// Every finite binary64 magnitude is decoded exactly in units of 2^-1074.
// Products and both rolling sums use nonnegative integers in units of 2^-2148;
// both signed input zeros represent the same integer zero. Rational fields
// round once to nearest-even using math/big.Rat.Float64. The coefficient numerator
// is derived exactly from c*2^49 at compile time. The root search brackets
// the exact root by integer bit length, constructs exact power-of-two endpoints
// with math.Ldexp, then compares squared adjacent binary64
// candidates and their exact midpoint; it never uses the published Variance.
// Subnormal publications are admitted and all output zeros are positive.
//
// Compute checks context, options, nil/empty input and resource admission before
// fully scanning grid and observed payloads in row order. ErrGrid takes precedence
// over ErrNonFinite at the same index, and any input scan failure precedes ready
// publication. ErrOverflow occurs only when correct publication rounds to infinity.
// Publication order is Variance, Volatility, Bipower, PositiveExcess. Once Variance
// rounds finite, the root and excess are necessarily finite, but Bipower can overflow.
// All failures return nil, never a successful prefix. Use errors.Is for sentinels.
//
// # Determinism, resource and ownership laws
//
// Original input order fixes the output coordinates. Exact updates remove the
// departing square and its left-boundary pair before adding the new terms.
// A valid unchanged prefix is bitwise invariant to an admitted future suffix.
// Chunk replay requires up to W-1 original preceding rows, including masks and
// resets; discard only their overlap outputs. There is no persistent stream state.
//
// At most MaxRows rows are admitted, regardless of W (which may reach MaxInt).
// Each exact sum requires at most 4216 bits, since finite magnitudes in minimum
// units are <2^2098 and there are at most 2^20 products. Time is O(n) at fixed
// bounds, including up to 52 exact root bisections per ready row (within 63).
// Space is O(n) detached points and bounded wide scratch, never a W-sized buffer.
// Point occupies 56 bytes on amd64; the maximum output payload is 56 MiB.
// Transient rational allocations may substantially exceed retained payload;
// benchmark the intended workload before live admission.
//
// Input is borrowed read-only during the call. Independent calls are safe on
// stable inputs; concurrent caller mutation is unsupported. VariationResult owns
// its Points, with nil-safe IsNil, At and Last; copying the result value shares its slice.
// Last reads the final scheduled coordinate in O(1), even if it is not ready.
// ComputeAt and ComputeLast are full-computation projections, not partial or
// reduced-memory kernels. Context is checked before phases, every 128 rows, before
// root search, at most every 16 comparisons and before returning success.
//
// # Non-goals and composition
//
// No price reconstruction, frequency inference, OHLC estimators, HAR fitting,
// annualization, statistical jump testing or trading policy belongs here. Use
// series.LogReturns on admitted contiguous price segments at the caller boundary.
// One unavailable price invalidates both adjacent return intervals. Do not add
// this observed statistic to a GJR-GARCH conditional variance as though they were
// independent risk sources. A future target must cover disjoint returns after t
// and must mature before scoring; see the realized_regime composite scenario.
//
// AI-Hints:
//   - Never use math.Sqrt(Variance) or subtract rounded Variance and Bipower.
//   - Never allocate by Window or multiply it by cadence without separate checked arithmetic.
//   - Preserve Gap and Warmup instead of treating their numeric zeros as observations.
//   - Do not truncate a grid to hide a later validation or publication error.
package rv
