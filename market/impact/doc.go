// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled implementation shortfall, horizon midpoint
// move and markout attribution for one order on a common price and quantity grid.
//
// Cost is signed execution price minus decision midpoint; positive is worse.
// Move is signed horizon midpoint minus decision midpoint. Markout is signed
// horizon midpoint minus execution price; positive favors the executing side.
// Buy uses +1 and Sell uses -1. All values are ticks per lot, not monetary P&L.
// CostAll uses all filled lots; the other three means use only MatchedLots.
// MoveMatched = CostMatched + MarkoutMatched whenever MatchedLots is positive.
// Nil denotes an undefined average or observation, never an exact zero.
//
// Both quote clocks must precede or equal their boundary and satisfy MaxAgeNS.
// Reference is bounded by DecisionNS; Mark by execution event plus HorizonNS.
// Confirmations can arrive after their horizon but not after CutNS. Pending
// and Missing are successful observation states; malformed evidence is an error.
// Source selection, revision identity and equal-timestamp ordering belong to the caller.
//
// Measure validates in two phases before publishing an owning result. Errors and
// cancellation return nil, never partial output. Input order is retained, no slices
// are retained, and At deep-copies rationals. Concurrent read-only use is allowed;
// callers must not mutate inputs during Measure or results during shared reads.
//
// Work is O(n), retained space O(n), bounded arithmetic scratch O(1). Wide
// intermediates accommodate 128-bit weighted sums and 65-bit denominators.
// The row payload is at most 64 bytes on conventional Go targets, excluding
// rational objects, words and allocator overhead; no physical memory guarantee.
//
// Non-goals: fees, funding, opportunity cost, position accounting, causal market
// impact, liquidity reservation and exchange reconciliation. A sweep is a model,
// not a confirmed fill. Do not deduct these price differences twice from actual P&L.
//
// AI-Hints: never mix filled and matched denominators, or use a quote available
// after its horizon, even when the report cut is later. Never infer actual fills
// from a change in cumulative order quantity.
package impact
