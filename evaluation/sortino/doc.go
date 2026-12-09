// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sortino computes the exact-input Sortino ratio of matched simple
// period returns and minimum acceptable returns (MAR), with independently
// rounded optional annualization. It is a batch risk summary, not a strategy.
//
// # Domain and policies
//
// Use this package for retrospective manager screening, minimum-return mandate
// audits and asymmetric shortfall comparisons on matched periods. Unlike Sharpe,
// positive excess does not enter downside; unlike drawdown, paired permutations
// preserve the score. The result is not a probability, quantile or loss limit.
//
// Compute is canonical. ComputeDefault selects K=0; ComputeWithAnnualization
// accepts explicit K. Both delegate to Compute, returning the complete artifact
// without copying inputs or introducing an alternative estimator.
// Compute accepts equal-length finite binary64 fractions, including all finite
// signed values. Economic admissibility, calendar, fees, missing observations,
// timestamp alignment and as-of provenance belong to the caller. No sorting,
// resampling, inferred zero target, DDOF, Stream or Snapshot is provided.
// Nil and empty slices are equivalent at length zero. A nil slice with a
// nonempty counterpart matches both ErrShape and ErrNilInput via errors.Is.
// Options.PeriodsPerYear must be finite and >=0; either signed zero disables
// scaling. Positive fractional K is permitted. AnnualizationIIDScaling names
// the conditional sqrt(K) convention, not an IID test or dependence correction.
//
// # Numerical law
//
// For exact e[i]=returns[i]-target[i], A=sum(e), B=sum(min(e,0)^2),
// downside=sqrt(B/n), and Sortino=A/sqrt(n*B). Both moments use all n.
// No centering or correction by n-1 occurs. Cauchy-Schwarz gives S >= -1,
// without clipping; positive scores have no universal mathematical upper bound.
// Negative constants yield exactly -1, including n=1. A finite binary64 number
// is an integer times 2^-1074. The
// kernel accumulates exact integer first and lower second moments at common
// dyadic scales; the scale cancels in the ratio. Trailing powers of two are
// removed before squaring and restored afterwards, without rounding. Exact
// squared rational ratios are rounded by integer square root and midpoint
// comparison (nearest-even), separately for Value and Annualized. For a
// positive rational square N/D, the root lattice unit
// u=max(floor(log2(N/D)/2)-52,-1074) lies in [-1074,971] after
// rejecting higher root binades. Scaling the squared ratio by 2^(-2u) needs
// at most 2148 shift bits; convert the nonnegative unit magnitude before
// doubling. For the scaled fraction a/b, exact midpoint comparison uses 4a
// versus b*(2q+1)^2 for q=floor(sqrt(a/b)). No wide intermediate is converted
// to float64. Exact magnitudes above MaxFloat64
// fail, including exact values just above the endpoint that could round down.
// Rounding to zero is allowed and canonicalized to positive zero. A positive
// K may recover a nonzero annualized score from a base score rounded to zero;
// if either required exact magnitude exceeds the finite range, neither is published.
//
// # Status, errors and cancellation
//
// An empty admitted batch yields ReasonInsufficient. A nonempty batch without
// exact negative excess yields ReasonZeroDownside. Both are successful non-nil
// results with false flags and +0 payloads. Otherwise Valid is true, Reason is
// empty, and AnnualizedValid equals K>0. Count is the entire admitted length,
// including zero and positive excess. A singleton with negative excess is valid;
// minimum reporting history is a caller policy, not an additional warmup rule.
// A defined zero is not undefined. Every error returns nil Result. Admission
// checks context (nil/canceled), options, shape, then finite pairs in ascending
// index order (return before target). No arithmetic error precedes that scan.
// Context is checked at index 0, every 1024 pairs, and immediately before
// publication. Concurrent cancellation and a data failure after admission are
// resolved by first observed failure. Classify sentinel and context errors with errors.Is.
// A usable context implementation is required; typed-nil or broken custom contexts
// are not inspected through reflection. An undefined result is not a failure.
//
// # Ownership, determinism and complexity
//
// Inputs are read-only, not retained. Result has detached scalars and immutable
// strings. IsNil structurally implements the Nilable convention without a core
// import. Independent calls are concurrent-safe on stable inputs; concurrent
// input mutation is unsupported, as is unsynchronized mutation of a shared result.
// Exact sums make paired permutations bit-invariant on successful calls.
// One input pass takes O(n) bounded-width arithmetic operations and O(1) extra
// space for fixed binary64 and machine-int widths. An exact excess takes at most
// 2099 bits; the sum and lower-square sum take at most 2162 and 4261 bits on a
// 64-bit int platform. Final products and shifts are also bounded; arithmetic
// cost varies with operand width. This is not an allocation-free or real-time API.
//
// # Non-goals and AI-Hints
//
//   - Do not substitute the standard deviation of losses, negative-only RMS,
//     or sample variance for the full-count lower moment.
//   - Use aligned per-period fractions, not prices or annual rate quotes. See
//     series.SimpleReturns for price transformations; respect its validity mask.
//   - Do not infer risklessness from zero_downside or evaluate a strategy from
//     Sortino alone. Sharpe and path-dependent drawdown measure different risks.
//   - Keep period IDs, data revisions, net/gross policy, MAR construction, Count
//     and reporting eligibility externally. CPI released after month end is a
//     retrospective target, not information available at the start of that month.
//   - Check error and flags before consuming values. Do not annualize rounded
//     Value; preserve the caller-selected K and scaling convention in reports.
//   - Square-root scaling is a convention even for IID returns; it does not
//     recompute lower partial moments of aggregated multi-period returns.
package sortino
