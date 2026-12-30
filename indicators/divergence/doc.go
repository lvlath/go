// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence matches confirmed price and feature extrema on one original row grid.
// It publishes causal geometric evidence for research and diagnostics, not predictions or trading decisions.
//
// # Domain scope and ownership
//
// The timeseries/pivots package owns local-extremum detection and mathematical
// confirmation. The caller supplies detached Point records, including the first
// actual availability coordinate of each confirmation. Match owns directional
// correspondence, feature retirement, the two independent comparison chains and
// publication of Pair and Event ledgers. Source identity, continuity, revision,
// equal-delivery group completion and external publication remain caller policies.
// The package neither computes RSI/MACD nor compares probability distributions
// (the latter belongs to numeric/information). It has no graph or matrix dependency.
//
// # Admission and coordinates
//
// A call covers one uninterrupted valid session on a shared original int64 row
// axis, never nanoseconds. Each point must satisfy
// 0 <= Pivot.Index < Pivot.KnownAt <= AvailableAt, with finite Pivot.Value and a
// kind of pivots.Peak or pivots.Trough. Both Index and mathematical confirmation
// increase strictly in each input; actual availability is nondecreasing. Negative
// levels, zero and subnormal values are valid. Signed zero levels are copied as +0.
// Empty and nil input slices are admitted; the zero Options value is not valid.
// MaxLag >= 0, MaxSpan > 0, MaxPoints > 0 and both finite amplitude thresholds >= 0
// are required. Lag/span are original row distances; thresholds use each series'
// own units. No defaults, hidden modes, interpolation, sorting or gap compression.
//
// # Matching and geometric evidence
//
// Process prices by increasing Index (also nondecreasing AvailableAt). For each
// price P, consume the unused same-kind feature F with largest F.Index satisfying
// F.Index <= P.Index, F.AvailableAt <= P.AvailableAt and P.Index-F.Index <= MaxLag.
// Admit all index-eligible members of the equal-delivery feature group first.
// Selected features and all earlier same-kind features are permanently retired.
// A missing match clears the previous pair of that price kind only. A pair beyond
// MaxSpan becomes a new anchor without evaluating its amplitude differences.
// Every other successful pair also replaces its prior anchor, whether or not a
// witness is emitted. A successful match uses a feature at most once; adjacent
// witnesses may share a complete pair and are not independent observations.
//
// For admitted adjacent pairs of the same kind, compute both binary64 differences
// dP=P2-P1 and dF=F2-F1, and check both for finiteness before comparing thresholds.
// Peak produces Bearish exactly when dP > MinPriceMove and dF < -MinFeatureMove.
// Trough produces Bullish exactly when dP < -MinPriceMove and dF > MinFeatureMove.
// No equality, epsilon, relative scaling or hidden-divergence mode is admitted.
// Pair.KnownAt is the maximum of both availabilities; Event.KnownAt is the maximum
// of both pair publication coordinates. Here these equal the corresponding current
// price's AvailableAt. Results follow price order, not wall-clock publication time.
//
// # Error, cancellation and resource law
//
// Admission order is nil context (ErrNilContext), context error, options
// (ErrOptions), combined point count and representable output payload (ErrBudget),
// then the price stream followed by the feature stream. At each row, ErrEvent
// precedes ErrOrder. Required nonfinite differences return ErrRange. Use errors.Is
// for classification; diagnostics identify invalid stream positions. Every failure
// returns nil, including cancellation; no partial ledgers escape. Cancellation is
// checked before stages, every 256 steps of both scans and both kernel cursors,
// and before publication. This bounds logical work, not real-time latency.
//
// Time O(p+f) includes admission and matching. The two monotone cursors retain
// one candidate and one previous pair for each kind: O(1) auxiliary space.
// Each output ledger reserves at most min(p,f) entries, even in a no-match call;
// total result capacity is O(min(p,f)). MaxPoints is a combined input count limit;
// payload representability is checked separately before allocation. Neither is a
// guarantee against runtime OOM, allocator overhead or external memory pressure.
//
// # Result, determinism and concurrency
//
// Match returns a non-nil MatchResult with non-nil Pairs and Events on success,
// including empty success. len(Pairs)+Unmatched equals len(price). Records are
// values with no input aliases; the two result ledgers do not alias each other.
// Independent calls share no mutable state. Concurrent reads of immutable inputs
// and results are supported; concurrent caller mutation is not. MatchResult.IsNil
// implements the nilable convention structurally; At and LatestEvent are nil-safe
// value queries. MatchEvents and MatchLatestEvent are full Match projections, not
// lower-memory or streaming kernels.
//
// With unchanged valid inputs and options, successful calls are deterministic.
// Appending a valid suffix with availability strictly beyond a completed delivery
// cutoff preserves earlier pair and event fields (including binary64 bits), if
// the extended call also succeeds. Equal-availability groups must be complete;
// a late historical correction is a new revision, not permission to rewrite a
// published decision. No batch continuation state or cross-session comparison is
// supplied. The caller must freeze the session history and replay its admitted prefix.
//
// # AI-Hints
//
//   - Never backdate a witness to Index or assume mathematical confirmation equals delivery.
//   - Split at real gaps, warmup discontinuities and model changes without renumbering rows.
//   - Never skip a blocked feature cursor head, wait for a right-hand candidate, or reuse a feature.
//   - Do not short-circuit the second numeric range check when the first amplitude fails.
//   - LatestEvent returns historical evidence; consume every event in a completed equal-delivery group.
//   - Report missing matches and scheduled opportunities separately from event counts; geometry is not probability.
package divergence
