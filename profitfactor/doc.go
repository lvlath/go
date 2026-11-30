// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor computes the realized profit factor of closed trading
// cycles using exact monetary accumulation and one nearest-even ratio rounding.
//
// # Domain and scope
//
// Compute is the canonical and only calculation entry point; it requires no
// options because the ratio and its validity policy are fixed. Each int64 is the
// net result of one completed trading cycle in a common currency and fixed
// monetary unit (cents, micros or satoshis). All int64 values are admissible.
// The caller's ledger is responsible for grouping fills, fees, funding,
// conversions, completeness, and as-of availability. Gross means aggregation
// across positive or negative net trade outcomes, not exclusion of expenses.
//
// This package is batch-only. It does not process open positions, prices,
// portfolio allocation, calendars, win-rate policy, trade signals, Stream or
// Snapshot. Use a separate marked-to-market equity series for drawdown, and
// aligned periodic returns for Sharpe or Sortino. PF is not a risk limit or a
// forecast of profitability. No implicit options or minimum trade count exist.
// A caller comparing mandates must admit comparable completed cycles and keep
// report-window, source revision, fee policy and unit metadata alongside Result.
//
// # Mathematical and numerical law
//
// For trade PnL p[i], gross profit P=sum(max(p[i], 0)) and gross loss
// L=sum(max(-p[i], 0)), where negation is mathematical, not int64.
// Each input contributes exactly one of Wins, Losses or Flat, so their sum is n.
// Both monetary totals are nonnegative big.Int values. Negative operands are
// widened before subtraction; MinInt64 therefore contributes exactly 2^63.
// No float64 conversion occurs before the exact big.Rat is formed. For L>0,
// Value is P/L rounded once to nearest-even binary64, including defined +0 for
// P=0. The totals are published as canonical nonnegative decimal strings.
//
// # Status and error law
//
// Empty (nil or zero length) input produces a non-nil Result with ReasonNoTrades,
// both strings "0", zero counts, Valid=false and Value=+0. Nonempty input with
// L=0 yields ReasonNoLosses, Valid=false and Value=+0, preserving sums and counts.
// Otherwise Valid=true and Reason="". No Inf or NaN is a successful output.
// Nil context interfaces fail with ErrNilContext; a canceled context fails
// with ctx.Err() before any trade processing. No options or shape checks apply.
// Cancellation is polled at index 0, every 1024 trades, and immediately before
// publication. The first observed failure is returned; a cancellation after the
// last check may not be observed. Every error returns nil Result. ErrOverflow
// is a defensive exact ratio range guard. It cannot occur for the current
// addressable int64 slice domain. Classify errors with errors.Is, not text.
// A usable context implementation is required; typed-nil custom contexts are
// not inspected. An undefined metric is a success, not an error.
//
// # Ownership, determinism and concurrency
//
// The kernel reads ascending indices once, without sorting or retaining input.
// Exact arithmetic yields bit-identical reports under arbitrary permutations.
// Same-sign subdivision preserves sums and ratio, but can alter trade counts
// and win rate. Mixed-sign subdivision need not preserve the ratio. Outputs
// are detached scalars and immutable strings; no mutable big.Int is exported.
// Result.IsNil checks pointer presence, not validity. Independent calls may run
// concurrently on read-only inputs; concurrent input mutation is unsupported.
// Caller synchronization is required for writes to shared Result instances.
//
// # Consuming and combining reports
//
// Compare only defined ratios and comparable cohorts. A positive Value does not
// imply positive net PnL: exact net PnL is P-L. Even Value=1 can correspond to
// slightly negative or positive net PnL when the exact ratio rounds to 1. For
// exact break-even or threshold checks, parse the monetary strings and compare
// exact integers or cross-products; never derive monetary PnL from Value.
// A pooled ratio is formed from pooled trades (or exact sums), not the arithmetic
// mean of individual PF values. Loss-free cohorts contribute their exact profit
// to pooled totals even though their individual ratios are undefined.
// The caller determines release eligibility, minimum counts and risk constraints.
//
// # Complexity and bounded arithmetic
//
// There are n exact addition/subtraction/classification steps. For n>=1, the
// largest sum is at most n*2^63, requiring at most 64+floor(log2(n)) bits.
// Since n<=MaxInt, the sums are strictly below 2^126 on a 64-bit architecture
// (2^94 on 32-bit). Counts never exceed n. A defined nonzero ratio lies strictly
// between 2^-126 and 2^126 on both architectures. Thus neither binary64 overflow
// nor underflow is reachable. Time O(n), auxiliary space O(1) on fixed Go
// architectures, including bounded decimal and rational finalization. In a
// variable-width analysis, sums and scratch occupy O(64+log n) bits and each
// addition costs O(ceil(B/w)) word operations for B-bit integers and w-bit words;
// rational reduction, rounding and decimal formatting are additional bounded
// finalization work. No input-sized allocation is required.
//
// # AI-Hints
//
//   - Do not use abs on a signed int64 or round monetary aggregates before division.
//   - Preserve exact decimal strings for audit; Value is a rounded dimensionless metric.
//   - Never substitute infinity for a zero denominator or rank undefined as measured zero.
//   - Do not treat partially closed fills as separate completed trading cycles.
//   - Do not average cohort PFs or infer exact break-even from rounded Value == 1.
//   - No epsilon, clamping, panic-based validation, reflection or embedded fixtures.
package profitfactor
