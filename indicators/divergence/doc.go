// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package divergence matches confirmed price and feature extrema on one original row grid.
// It provides causal geometric evidence, not probabilities or trading instructions.
//
// Inputs must belong to one uninterrupted valid session, with strictly increasing
// pivot indices and confirmations and nondecreasing actual availability. The package
// does not detect extrema, resample observations, infer release times or fill gaps.
// Unlike numeric/information, it does not compare probability distributions.
// Each price consumes at most one available feature of the same kind, selecting
// the latest eligible index at or to its left. Missing matches reset that kind only.
// Strict amplitude thresholds use finite binary64 differences; signed zero is canonical.
// Results follow price order, own their storage and are nil on every failure.
// Cancellation is polled at stage boundaries and every 256 cursor steps.
// Time O(p+f), result capacity O(min(p,f)) <= O(p), auxiliary space O(1). The budget bounds input counts
// and representable output payload, not runtime allocator overhead or physical RAM.
// MatchEvents and MatchLatestEvent project the canonical Match result without
// changing options or bypassing validation; the latest witness may be historical.
// Independent calls are safe; callers must not mutate inputs during computation.
// AI-Hints: never backdate a witness to an extremum index or join across real gaps.
package divergence
