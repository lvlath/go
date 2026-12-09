// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner composes EMA(close) and Wilder ATR into aligned volatility bands.
// It is a stateless numerical feature extractor, not a strategy or execution engine.
//
// # Scope and public operations
//
// Compute is the canonical batch facade. ComputeSMA and ComputeFirst explicitly
// select an EMA seed while retaining caller-selected periods and multiplier.
// ComputeClassic explicitly selects EMA(20), Wilder ATR(10), k=2, SeedSMA.
// Other Keltner conventions exist; Options{} is invalid, not the named preset.
// All facades delegate to [Compute] and return the same [Result] type. Use
// [Options] for a persisted configuration, [ComputeSMA] or [ComputeFirst] for
// seed selection, and [ComputeClassic] only for its explicit preset.
//
// # Mathematical contract
//
// For the published EMA E and published Wilder ATR A, at a jointly ready index:
//
//	Middle = E
//	Upper  = RN64(E + k*A)
//	Lower  = RN64(E - k*A)
//	Valid  = EMA.Valid && ATR.Valid
//
// RN64 means nearest-even binary64 rounding; the bands use math.FMA to avoid
// separately rounding k*A. The dependency values have already been rounded by
// their own public recurrences. No duplicate EMA or ATR kernel is implemented.
// The first valid index is max(EMA readiness, ATRPeriod-1); EMA readiness is
// MeanPeriod-1 for SeedSMA and zero for SeedFirst. Every unavailable row has
// positive zero in all three channels. Valid zero is an actual measurement;
// a valid negative exact band may round to negative zero.
// Required TR overflow is an error even if no final Keltner row would be ready.
// Both rounded bands must be finite. An exact band slightly outside the finite
// range may round to MaxFloat64 and succeed; this is not a strict exact-range
// rule. Fused rounding preserves cancellation residues and subnormals. Numeric
// Lower <= Middle <= Upper does not imply the current close is inside.
// Displayed band subtraction can lose width or overflow; it is not exact ATR.
//
// # Domain, precedence and errors
//
// MeanPeriod is in [1, MaxInt-1], ATRPeriod in [1, MaxInt], Multiplier is finite
// and strictly positive, and Seed is ema.SeedSMA or ema.SeedFirst. Period counts
// observations; it never determines a period-sized allocation in this package.
// Finite aligned candles must satisfy low <= close <= high; signed prices and
// subnormals are allowed. Empty histories accept any nil/empty combination and
// return non-nil empty slices. An admitted short history can succeed without
// any ready row. If First is selected, P>n does not itself prevent readiness
// when Q<=n.
// The capacity check admits n <= MaxInt/51, including dependency slice payloads.
//
// The order is context (ErrNilContext or ctx.Err), options (ErrInvalidOption),
// shape (ErrNilInput for a missing channel, otherwise ErrShape), aggregate slice
// payload capacity (ErrOverflow), whole-history finiteness (ErrNonFinite),
// whole-history candle geometry (ErrBar), EMA, ATR, then assembly. A later NaN
// takes precedence over an earlier finite invalid candle. Every pass is ascending.
// Dependency overflow preserves both error identities; dependency context errors
// may be stage-wrapped. Classify using errors.Is, never error text. No partial
// result is returned on any error, including unrepresentable rounded bands.
//
// # Cancellation and publication
//
// Context is checked before input access, at least every 1024 observations in each
// local validation and assembly pass, between public dependency calls and before
// publication (empty histories publish after the final admission check). A race
// between input errors and cancellation after admission has no prescribed order.
// Cancellation after the last successful check cannot revoke a published result.
// Supply a valid context implementation; typed-nil or contract-breaking custom
// contexts are not supported. No reflection or panic-based validation is used.
//
// # Ownership, concurrency and complexity
//
// Calls are stateless and deterministic in ascending index order. Inputs are
// read-only during calls. Outputs are detached and caller-owned, without retained
// state. Independent calls can share immutable inputs; concurrent mutation is
// unsupported without caller synchronization. Result.IsNil checks pointer
// identity, not readiness. Time O(n), including dependency computations with
// fixed-width binary64 arithmetic; Space O(n), including the public batch
// dependencies. Output slice payload is 25*n bytes, with up to 26*n additional
// dependency channel bytes, excluding headers, runtime rounding and scratch.
// Arithmetic size admission cannot guarantee available physical memory.
// Each nonempty successful result has four independent backing arrays; none
// aliases either dependency or the caller inputs. A shallow Result copy shares
// the arrays. Assembly needs constant scalar scratch beyond owning output.
//
// # Non-goals and AI-Hints
//
// No Stream, squeeze, momentum, trading signals, calendar, interpolation or order
// execution is provided. Callers govern chronology, revisions, gaps and bar
// finality; historical corrections require explicit replay. For pre-bar decisions
// use an earlier available channel, not a current-inclusive band. Never duplicate
// dependency kernels, infer readiness from zeros, use a rounded intermediate width,
// or reuse a dependency buffer as public result storage. Compose squeeze with
// bbands only in caller code, checking both masks and adjacent known states.
// Strict containment compares displayed bands, not hidden exact values; equality
// is not containment and unknown breaks release adjacency. No Snapshot is
// exposed. Successful prefixes are bitwise invariant under successful extension
// with the same origin and options, but later invalid data can reject the full
// call. Replay from the same original history after corrections; both recurrences
// can propagate changes beyond their nominal periods. Source availability and
// decisions remain external. Read docs/KELTNER.md and the five checked examples
// for formulas, practical policy selection and a reproducible composition audit.
package keltner
