// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg detects causal three-bar Fair Value Gaps from closed price bars.
// A Gap is a confirmed geometric event, not a trade, order, or fill state.
//
// # Domain and policy
//
// Detect accepts equally sized non-nil high and low slices of finite binary64
// prices. Each bar must satisfy low <= high. Negative prices, subnormal values,
// equal endpoints and both signs of zero are admissible. Options.MinimumWidth
// must be finite and nonnegative, in the same absolute price units as the input.
// Options{} admits every strictly positive gap; touching ranges never qualify.
// The middle bar is validated but has no body, direction, or impulse filter.
// Empty non-nil histories and histories shorter than three bars succeed with an
// empty non-nil event slice only after all supplied values have been validated.
//
// # Geometry and causality
//
// For each i >= 2, the first, middle and confirmation indices are i-2, i-1 and i.
// A bullish candidate requires low[i] > high[i-2] and has original endpoints
// [high[i-2], low[i]]. A bearish candidate requires high[i] < low[i-2] and has
// endpoints [high[i], low[i-2]]. Both require the exact difference Upper-Lower
// to be at least MinimumWidth. Valid bar geometry makes the directions mutually
// exclusive; the scan emits at most one event per index in increasing ConfirmedAt
// order. Overlapping zones at distinct confirmation indices remain separate.
//
// The event becomes observable no earlier than the third bar's close. ConfirmedAt
// is an input-relative index, not a timestamp, and batch publication occurs only
// after the whole call succeeds. For a valid unchanged prefix and a valid extension
// scanned with the same policy, restricting the extended result to confirmation
// indices within the prefix exactly reproduces its earlier events. Future touches,
// crossings and expiry never remove events. An invalid extension may instead fail
// validation atomically; a revised historical bar is a new input, not a continuation.
//
// # Exact threshold arithmetic
//
// The kernel compares the mathematical difference of the supplied binary64
// endpoints with the supplied binary64 threshold, without an epsilon. Rounded
// subtraction is decisive when it differs from the representable threshold;
// equality requires the sign of an exact FastTwoSum residual with magnitude-
// ordered operands and explicit binary64 rounding points. A rounded positive
// infinity is greater than every admissible threshold, so even an exact width
// above MaxFloat64 can be accepted. Both published endpoints remain finite and
// preserve their original bits, including signed zero. Width is not a result
// field; subtraction by a consumer is not an exact substitute for this predicate.
//
// # Public surface and ownership
//
// Detect is the canonical []Gap facade. DetectDefault delegates with Options{};
// DetectWithMinimumWidth selects only the caller's absolute threshold.
// DetectBullish and DetectBearish project the fully validated canonical event list
// onto one direction without changing its arithmetic, indices or order. A proper
// subset is copied into detached exact-size storage; an all-matching list is reused.
// DetectResult attaches BarCount (all validated input bars, including context bars)
// and a value copy of Options without duplicating the event array.
//
// Successful slices, including Result.Gaps, are non-nil and caller-owned. Every
// failed detection or projection returns nil, never a partial result. IsNil on
// *Result implements core.Nilable structurally without importing core: it reports
// pointer absence, not event count or validity. A zero-value caller-built Result
// is not proof that a scan ran. Clone returns nil for a nil receiver; otherwise it
// copies metadata and event values into independent storage, preserving nil versus
// non-nil empty Gaps. It does not validate caller-modified fields and has no context.
// The package neither mutates nor retains input slices or other external state.
// Independent calls may read the same immutable data concurrently; mutation of
// inputs during a call or of a result during Clone is unsupported. Shallow copies
// of Result alias Gaps; use Clone for independently mutable copies.
//
// # Errors and interruption
//
// Absent concurrent cancellation, validation precedence is ErrNilContext, an
// existing ctx.Err(), ErrInvalidOption, ErrShape, ErrNilInput, ErrNonFinite, then
// ErrBar. Shape precedes nil slices, including a nil/nonempty mismatch. Finiteness
// is checked across the entire input (ascending index, high before low) before
// any geometry check, so a later nonfinite price outranks an earlier invalid bar.
// Within the geometry category the earliest invalid index wins. Price diagnostics
// wrap their sentinel; use errors.Is, not error text. A typed-nil custom context
// is not supported; supply a usable context.Context or context.Background().
//
// Each price-validation pass and scan polls cancellation at its first iteration
// and every 1024 records thereafter. Validation and successful publication have
// explicit final polls. Directional compaction also polls at its first event and
// every 1024 events, then after any subset copy; DetectResult checks again before
// publishing metadata. An observed context error is returned unchanged at the
// poll, discarding unpublished work. Cancellation after the last check may not
// be observed; allocation and copy operations are not interruptible individually.
//
// # Complexity
//
// For n bars and g canonical events, Detect takes O(n) time including validation,
// O(g+1) event storage including amortized slice growth, and O(1) auxiliary space
// excluding that storage. There are at most max(0,n-2) events and no n-sized
// reservation for an empty output. Exact comparison uses constant-size scalar
// arithmetic without per-candidate heap allocation. Directional projections take
// O(n+g) time and O(g+1) transient space, not just space for the retained direction.
// DetectResult adds O(1) metadata; IsNil is O(1); Clone takes O(g+1) time and space
// for g stored events. These are algorithmic bounds, not OOM recovery or latency
// guarantees. Dense results can incur backing-array growth and copy costs.
//
// # Composition, non-goals and AI-Hints
//
// The caller establishes closed-bar availability, chronology, price units, source
// revision, continuity, market identity and any event release policy. Do not delete
// missing bars to create false adjacency. For a chunk owning [s,e), provide the
// slice [max(0,s-2),e), translate all three indices by its base and publish only
// confirmations within [s,e); merge successful chunks in core-range order. Reject
// the full distributed job on failure; local validation order is not necessarily
// the same as global error-category precedence. Use identical options and data
// versions. Reevaluate affected windows after historical corrections.
//
// Convert ticks or basis points to an absolute threshold outside this package using
// a causally available reference. No varying per-bar threshold, Stream, Snapshot,
// calendar, timestamp validation, fill/touch/expiry state, order execution, or
// liquidity/return forecast is implemented. There are no cross-package production
// imports. A later OHLC crossing does not prove a fill at the boundary. Never
// backdate an event to First or Middle, infer institutional activity from geometry,
// or use a rounded displayed width as the acceptance rule. For research outcomes,
// preserve the event ledger and label later observations separately, with explicit
// horizons, source availability, censored cases and out-of-sample evaluation.
package fvg
