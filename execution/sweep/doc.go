// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sweep computes deterministic visible-depth order book sweeps with exact
// integer notional and rational VWAP.
//
// # Domain and admission
//
// Compute accepts a validated immutable orderbook.SnapshotResult and an explicit
// Request on one caller-certified instrument grid and observation cut. Prices are
// positive integer ticks, quantities are indivisible lots, and nominal amounts
// are tick-lots. Buy consumes the complete ask side in ascending price order;
// Sell consumes the complete bid side in descending price order. Feature Depth
// selects the prefix used by orderbook metrics, not the extent of executable ranks.
// Lots must be positive and ParticipationBPS must be in [1, FullBPS]. An enabled
// price limit is positive and inclusive. A nominal budget is available only for
// Buy; an enabled zero budget is distinct from a disabled budget. Disabled fields
// must be zero. There is no implicit participation rate or currency conversion.
// Compute is canonical. ComputeBuy, ComputeSell, ComputeBuyLimit,
// ComputeSellLimit, ComputeBuyBudget and ComputeBuyBudgetLimit construct only
// explicit Request values and return the complete Result unchanged. Result is
// the owning type;
//
// # Mathematics and determinism
//
// Each displayed quantity q admits floor(q*B/10000) lots at its original rank,
// where B is ParticipationBPS. Quotient-remainder decomposition prevents uint64
// overflow. Fractional participation is discarded independently at each rank.
// For each examined rank, Checked increases before testing price and then budget.
// An explicit positive-tick range guard at rank access protects the signed-to-
// unsigned arithmetic boundary and preserves orderbook.ErrPrice if violated.
// If admitted, take the minimum of available lots, remaining requested lots, and
// floor(remaining budget/price) when enabled. Only positive consumption generates
// a Part; its Rank remains the original book coordinate. Filled takes precedence
// after consumption. A partially consumed level with insufficient remaining
// budget stops at BudgetLimit; a fully consumed level defers the decision to the
// next rank. Exhaustion of the last rank with a positive remainder is EndOfBook,
// even if the budget is exactly exhausted there.
//
// Taken + Remaining = Requested, and Notional = sum(PriceTick*TakenLots).
// Since Taken <= MaxUint64 and each tick <= MaxInt64, the nonnegative exact
// nominal needs at most 127 bits. A bounded two-word accumulator preserves it
// without intermediate floating arithmetic. VWAP = Notional/Taken; CostFromBest
// is VWAP minus the original best ask for Buy, or original best bid minus VWAP
// for Sell, in average price ticks. Both rationals are nil when Taken is zero;
// Notional is always a non-nil integer (zero if no lots), and Parts is nil if empty.
//
// # Error and cancellation laws
//
// A nil context precedes an already canceled context, then snapshot Metrics
// admission, then Side, Lots, ParticipationBPS, price limit and budget. Snapshot
// errors retain both ErrSnapshot and the underlying classification via errors.Is.
// Cancellation is checked at phase boundaries, before each block of at most 256
// ranks in both walks, and before publication. Observed cancellation or any other
// error returns nil, error; a successful unmet request is not an error. Part
// diagnoses nil receivers and invalid positions without indexing invalid storage.
// IsNil checks pointer identity only; a non-nil zero Result has no parts and is
// not a published witness. Typed-nil context implementations are unsupported.
//
// # Ownership, concurrency and resources
//
// Compute borrows the snapshot for the duration of the call and never retains
// its memory. Concurrent independent calls on an immutable book are safe. The
// result owns its scalar parts, integer and two independent rational objects;
// mutating one result cannot alter the book or another call's result. Copying
// Result by value shares its slice backing storage and reference fields.
// Do not concurrently mutate a shared result or overwrite a shared snapshot.
// Two passes use one canonical walk: count and then fill the exact-length slice.
// Time is O(d) in checked ranks; space is O(k) in positive parts plus bounded
// exact-number storage. Metrics has bounded constant cost in book length. The
// part payload is at most orderbook.MaxLevels (65536) * 32 bytes (2 MiB) on amd64,
// excluding metadata, allocator overhead and the borrowed book. No slice is
// allocated for zero parts. Runtime OOM is not a recoverable resource sentinel.
//
// # Limitations and AI-Hints
//
// The result models only currently displayed, independently capped liquidity.
// It does not reserve capacity, place orders, predict fills, reconstruct L2 from
// L1, account for commissions, latency, queue position, hidden orders or impact.
// Repeated scenarios on one snapshot are alternatives, not cumulative fills.
// The application owns consumed-capacity accounting, source synchronization,
// conversion to exchange grids and confirmed execution reconciliation.
// Never carry participation remainders across ranks, derive the best-price
// baseline from the first positive part, or add spread to CostFromBest.
// A finer lot grid changes the participation result: 1% of 199 whole XRP is
// one XRP; 1% of 1990 tenth-XRP lots is 19 lots (1.9 XRP).
package sweep
