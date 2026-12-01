// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg detects causal three-bar Fair Value Gaps from closed price bars.
// A Gap represents a confirmed geometric event, not a trade, order or fill state.
//
// # Domain and policy
//
// Inputs are equally sized non-nil slices of finite signed high/low prices, with
// low <= high at each index. Options.MinimumWidth is a finite nonnegative
// absolute threshold. Touching ranges are not gaps, even at zero minimum width.
// The middle bar is validated but has no additional impulse filter. The caller
// is responsible for chronology, synchronized closed bars and missing-bar policy.
//
// # Causality and numerical contract
//
// Bullish events use [high[i-2], low[i]] when low[i] > high[i-2]; bearish events
// use [high[i], low[i-2]] when high[i] < low[i-2]. Both require an exact width
// at least MinimumWidth, even if the real difference exceeds MaxFloat64.
// Each event has original endpoints and ConfirmedAt = First+2. Events are
// ordered by confirmation index, with at most one per index. Successful valid
// extensions with unchanged history and options preserve all historical events.
//
// # Public surface and ownership
//
// Detect is the canonical []Gap facade. DetectDefault and DetectWithMinimumWidth
// select explicit policies; DetectBullish and DetectBearish project its events
// without weakening validation. DetectResult attaches BarCount and Options to
// the same event list. Result implements IsNil for typed-nil interface checks;
// Clone creates independently owned event storage. All successful detection
// slices are non-nil, including empty histories. Every failure returns nil.
// No input mutation, retention, shared state or external I/O occurs. Concurrent
// calls on immutable inputs are safe; caller mutation during a call is unsupported.
//
// # Errors, interruption and complexity
//
// Validation checks context, options, shape, nil inputs, all finite values,
// then bar geometry. Errors support errors.Is; context cancellation is returned
// unchanged at a poll. Polls occur every 1024 records per linear pass and before
// successful publication. No partial results are published. Detect takes O(n)
// time and O(g) result storage for g events including amortized slice growth,
// with O(1) auxiliary space. Directional projections may temporarily retain all
// canonical events; Result adds O(1) metadata and Clone takes O(g+1) time and space.
//
// # Non-goals and AI-Hints
//
// No timestamps, live bar closure, gap filling, expiry, trading decisions,
// order execution or evidence of institutional activity. Never filter historical
// events using future bars or backdate their availability to First or Middle.
// Chunk with up to two preceding bars and translate all three indices into global
// coordinates. Convert relative thresholds to price units outside this package.
package fvg
