// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape extracts correctly rounded, dimensionless morphology from
// individual closed OHLC observations, preserving the original price direction
// and distinguishing missing observations from valid zero-range candles.
//
// # Domain and non-goals
//
// Bar holds four finite binary64 prices in one caller-selected unit, including
// negative prices, signed zeros and subnormal values. Each admitted bar obeys
// Low <= min(Open, Close) <= max(Open, Close) <= High. Shape describes only the
// geometry of that observation. The package neither builds bars from ticks nor
// establishes source completion, calendar membership, price-grid conformity,
// trend, pattern probability, future confirmation, execution or profitability.
// The instrument's payoff convention is not part of its quoted price geometry.
//
// # Public surface and implementation
//
//   - Describe and DescribeOHLC validate and describe one value-copy of a bar.
//   - Series and SeriesOHLC admit a context and an index grid, then compute a
//     detached Shape slice in ascending index order. The latter reads aligned
//     price columns directly without materializing an intermediate []Bar.
//   - Analyze and AnalyzeOHLC delegate to the corresponding slice facade and
//     transfer its backing array into a nilable Result without copying rows.
//   - Result.IsNil reports pointer presence, Len counts original slots, At
//     returns a value copy, and Clone detaches the current slice contents.
//
// # Shape and numeric laws (version 1)
//
// A missing row is Shape{} (Valid=false, Defined=false). A validated flat bar
// is Shape{Valid:true} (Defined=false). A positive-range bar has both flags true.
// Put a=min(Open,Close), z=max(Open,Close), and R=High-Low in exact arithmetic.
// Body=(z-a)/R, Upper=(High-z)/R and Lower=(a-Low)/R are independently rounded
// to nearest binary64, ties to even. Each lies in [0,1]. Their exact sum is one;
// the published sum need not be exactly one. Zero ratios are positive zero.
// DirectionUp, DirectionDown and DirectionUnchanged encode the strict comparison
// of Close with Open, not the rounded body. A nonzero move may round to Body=0.
// Flat and missing rows never have measurable proportions. No warm-up is required.
//
// Certified exact differences admit direct division; otherwise the same kernel
// decodes finite prices into fixed-width integer magnitudes in units of 2^-1074
// and rounds the exact ratios from quotient and remainder. The range may exceed
// MaxFloat64 without causing an error. The fallback is not an approximate mode;
// all paths implement the same independent nearest-even contract.
//
// # Admission, errors and publication
//
// Scalar validation checks finiteness (ErrValue) before geometry (ErrOHLC).
// A scalar error returns Shape{}. Batch admission rejects a nil context interface
// (ErrInput), then observes ctx.Err(), then checks any non-nil mask length
// (ErrShape). Column input additionally checks all column lengths and the
// conservative output payload bound of math.MaxInt/32 rows (ErrShape).
// Arbitrary typed-nil context implementations are unsupported. A nil mask
// admits every row; a false entry prevents all reads of that row's OHLC values.
// Empty aligned input returns a non-nil empty slice, or a non-nil Result with
// such a slice, subject to the same admission and final cancellation checks.
//
// The first rejected present row in ascending index order determines the row
// error; finiteness precedes geometry within that row. Indexed diagnostics
// preserve errors.Is classification. Cancellation is checked at admission,
// before indices 256, 512, etc., including masked rows, and before publication.
// A detected cancellation returns ctx.Err(); no partial result is published on
// any batch error. Cancellation is cooperative, not a hard deadline or OOM guard.
// Result.At rejects a nil receiver with ErrNilResult before checking the index;
// an out-of-range index yields ErrIndex. Both return Shape{} on failure.
//
// # Determinism, ownership and concurrency
//
// The input index is the sole batch ordering key. Each row depends only on its
// own admitted prices. Successful chunks concatenate bit-identically to a full
// successful batch; a valid changed suffix does not alter earlier shapes.
// Input slices remain caller-owned and must not be mutated during a call;
// read-only column aliases and independent concurrent calls are supported.
// Outputs are detached and mutable by their owner. No internal state, retained
// input, options, stream or snapshot is needed. Concurrent mutation of a Result
// during reads or Clone is unsupported. Clone preserves current value bits and
// nil versus non-nil empty slices; it does not validate caller modifications.
// A shallow copy of Result aliases Shapes. *Result structurally satisfies
// core.Nilable without importing graph infrastructure; IsNil is not a validity
// predicate. Nil Len is zero, nil Clone is nil, and Len includes missing rows.
//
// # Causal composition
//
// Morphology at index t is available when the caller receives final OHLC at t.
// It supplies no timestamp or KnownAt field. Join with independently computed
// features only on admitted original indices and actual availability times.
// A pivot location is not its confirmation time; a double-turn geometry event
// is not a later neckline crossing. Gate consumer rules by the latest required
// input availability. For pattern retrieval, the caller selects complete
// feature windows and an explicit DTW cost; the kernel neither fills missing
// data nor assigns labels. Keep source revision, profile/rule identity and
// next index outside the package; corrections produce a new artifact revision.
//
// # Complexity and resource policy
//
// Describe uses O(1) time and auxiliary space in the fixed binary64 domain.
// The exact path uses 33-word unsigned integers and at most 52 fractional
// division steps per ratio; its constant factor is larger than direct division.
// Successful scalar work needs no heap buffers. Batch time is O(n), output
// O(n) and auxiliary space O(1); masked slots still occupy output and scan time.
// Analyze adds a constant-size result header, not another row buffer.
// IsNil, Len and At are O(1); Clone is O(n) time and storage for n stored rows.
// Runtime memory exhaustion is outside the error contract. Measure allocation
// counts and latency on the chosen toolchain and input scale.
//
// # AI-Hints
//
// Never subtract one from scaled endpoints to recover small spreads. Finiteness
// of a difference does not certify its exactness. Never force rounded ratios to
// sum to one, infer Direction from Body, or treat missing and flat as equivalent.
// Keep mask admission before payload reads, and errors before flags. Use
// SeriesOHLC for aligned columns; do not truncate columns or compact gaps.
// Do not backdate pivot or double-turn confirmation, treat an engineered
// morphology threshold as a probability, or infer a trade from a closed price.
package candleshape
