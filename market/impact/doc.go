// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package impact measures exact filled implementation shortfall, horizon midpoint
// move and markout attribution for one order on a common price and quantity grid.
// It separates execution quality from observed subsequent market movement without
// claiming that the order caused that movement.
//
// # Economic scope and units
//
// The caller supplies the decision quote, original intended lots and confirmed
// execution records. Prices are positive integer ticks, quantities positive integer
// lots and clocks nonnegative nanoseconds on one caller-certified timeline.
// With decision midpoint M0, fill price P, horizon midpoint M and side sign s:
//
//   - Cost = s*(P-M0): positive is adverse to the executing side.
//   - Move = s*(M-M0): signed change in market midpoint since the decision.
//   - Markout = s*(M-P): positive favors the executing side, not its counterparty.
//
// Buy uses +1, Sell uses -1. Values are ticks per lot, not monetary P&L. CostAll
// uses every confirmed lot; CostMatched, MoveMatched and MarkoutMatched use
// exactly MatchedLots. MoveMatched = CostMatched + MarkoutMatched whenever defined.
// A nil rational denotes an undefined observation or average, never an exact zero.
//
// # Temporal admission and observation state
//
// Both quote clocks must satisfy 0 <= EventNS <= AvailableNS <= boundary and
// boundary-EventNS <= MaxAgeNS. The reference boundary is DecisionNS; a mark's
// boundary is DueNS = fill.EventNS + HorizonNS, with checked addition. Positive
// bid and strictly higher ask are required. HorizonNS > 0, 0 <= MaxAgeNS <
// HorizonNS and CutNS >= 0. Equal timestamps require caller-certified ordering.
// Confirmations may arrive after DueNS but not after the inclusive CutNS. Sequence
// is positive and strictly increasing, AvailableNS nondecreasing; event times may
// be out of order. The caller selects the quote and certifies provenance/revision.
// Pending means DueNS > CutNS; Missing means elapsed without a mark; Matched means
// elapsed with an admitted mark. Pending and Missing retain Cost only. A malformed
// supplied mark is an error, never an automatically repaired absence.
//
// # Implementation and errors
//
// Measure is the canonical facade. MeasureAt substitutes only the cut; MeasureExact
// sets zero age. Neither filters fills nor selects quotes. The first pass admits
// context, options, order, reference and extent, then validates every row before
// any retained result allocation. Within a row, sequence/delivery order precedes
// clocks, price/quantity, overfill, due overflow, mark presence, mark time and prices.
// Errors are sentinel-classifiable with errors.Is; row errors retain original index.
// The second pass computes exact signed double-tick numerators in local big.Int
// scratch and publishes reduced big.Rat values with the appropriate lot denominator.
// Cancellation is checked at phase boundaries and before blocks of at most 128 rows.
// Every error returns nil, never a partial report. Nil input is an error; explicit
// empty input succeeds with full residual and nil means/Rows.
//
// # Ownership, determinism and complexity
//
// Both passes preserve the caller's delivery order; no sort, rounding or wall-clock
// reads occur. Inputs are borrowed during a call but not retained. Result owns its
// rows and rational numbers; At deep-copies each defined rational. IsNil checks
// pointer identity only, including a typed nil behind an interface. A shallow
// copy of Result or Row shares pointer fields; concurrent mutation is unsupported.
// Work is O(n), retained space O(n), bounded arithmetic scratch O(1). Unweighted
// double-tick differences have magnitude below 2^64, weighted sums below 2^128,
// and the doubled lot denominator may require 65 bits. MaxFills is 65536. Row
// structural payload is bounded by 64 bytes on conventional 32/64-bit targets;
// rational objects, integer words and allocator overhead are additional. No RSS
// bound is promised. At is O(1) for original bounded-width values, proportional
// to word length if the caller has enlarged its rational fields.
//
// # Composition and AI-Hints
//
// Orderbook describes displayed liquidity, sweep models consumption, and asof
// may select caller-owned quote witnesses. These are application composition
// edges, not imports of this package. Never construct confirmed executions from
// modeled Parts or cumulative order quantity deltas. Rebuild marks independently
// for each horizon; never use a quote available after DueNS, even if CutNS is later.
// Never mix CostAll with MarkoutMatched in the matched identity. Do not subtract
// midpoint cost again from P&L already based on actual fill prices. Fees, funding,
// opportunity cost, position accounting, causal impact, Kyle lambda, Amihud, Roll,
// liquidity reservation and exchange reconciliation are outside this package.
package impact
