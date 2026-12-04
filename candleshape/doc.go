// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape provides exact morphological candlestick geometry and proportion analysis.
// It consumes completed OHLC observations and publishes independent, stateless value artifacts.
//
// # Domain and non-goals
//
// Bar carries four finite prices in a common unit, including negative and subnormal
// prices. Shape carries independently rounded body, upper and lower proportions,
// original movement direction and two presence/readiness flags. Describe is the
// scalar facade; DescribeOHLC accepts separate scalar prices. Series and SeriesOHLC
// preserve the original input grid for row and column inputs. Analyze and
// AnalyzeOHLC add a nilable Result with indexed queries and detached cloning.
// The package does not
// infer bar completion, sessions, tick size, future trends, forecasts, or orders.
//
// # Contract laws (version 1)
//
//   - Low <= min(Open, Close) <= max(Open, Close) <= High.
//   - A missing row is Shape{}; an admitted flat row is Shape{Valid: true}.
//   - A measurable row has both flags true, ratios in [0,1], and direction in {-1,0,+1}.
//   - Each exact quotient is rounded independently to nearest binary64, ties to even.
//     All zero ratios are positive; no residual normalization is performed.
//   - Series validates context, cancellation and mask length before reading bars,
//     then checks admitted rows in index order (nonfinite before geometry). Column
//     input additionally requires all column lengths to match and portable output-size admission.
//   - Cancellation is checked before work, every 256 indices and before publication.
//   - Errors are sentinel-compatible; a series error returns nil, not a partial prefix.
//     Result.At distinguishes nil receivers (ErrNilResult) from invalid indices (ErrIndex).
//   - A correct empty series is non-nil and empty; nil masks admit all observations.
//
// # Numerical policy and complexity
//
// Certified exact float64 differences allow direct division. Other cases use
// unsigned fixed-width integers in units of 2^-1074, with exact remainder-based
// rounding. Opposite-extreme subtraction never has to fit in float64. Describe
// uses O(1) time and bounded stack space for binary64. Series uses O(n) time,
// O(n) detached output, and O(1) auxiliary storage. No configurable modes or
// hidden model state are needed for this contract. The column facade builds no
// intermediate []Bar; Analyze adds only a constant-size result header.
//
// # Ownership, causality and concurrency
//
// Inputs are caller-owned and read-only for the duration of a call; output is
// detached and mutable by its owner. Independent calls are safe concurrently;
// concurrent mutation of input slices is unsupported. There is no warm-up or
// look-ahead. Chunk concatenation equals a full call on the same admitted input.
// Availability is the availability of final OHLC, not a predicted event time.
// Shape is a value; *Result implements the core.Nilable method contract. IsNil
// reports pointer nilness, Len counts all slots, At returns a value copy, and
// Clone copies the current caller-owned slice (including nil versus empty).
// A nil context interface is rejected; arbitrary typed-nil Context implementations
// are outside the domain.
//
// # AI-Hints
//
// Never normalize endpoints by High before subtraction: small real spreads may
// disappear. Never derive direction from rounded Body. Gate pattern rules on
// Defined; treat missing and flat states separately. Preserve errors.Is and
// do not infer future-confirmed pivots from an immediately available shape.
package candleshape
