// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package shortfall implements exact fixed-quantity implementation shortfall attribution.
// It measures one instrument and one side against a decision midpoint and a fixed end.
//
// # Domain and laws
//
// Q is a positive quantity fixed before execution. Price cost sums adverse deviations
// on confirmed lots; signed fees sum on the same cohort when every fee is known.
// The residual is known only under an independent completeness assertion. Positive
// residuals require a terminal quote; confirmed zero residuals do not. Total cost
// requires all components and a complete ledger. Empty known cohorts have exact zero
// price and fee sums, not proof of zero intention cost.
//
// # Temporal policy
//
// Executions belong to [DecisionNS, EndNS), with EventNS <= AvailableNS <= CutNS.
// Sequence increases and delivery time does not decrease; event order can differ.
// Both quote clocks must be at or before their own benchmark boundary, with age
// measured from the event. Pending is independent of completeness and fee evidence.
// A complete ledger before EndNS is invalid. Missing terminal evidence has zero payload.
//
// # Numeric and ownership policy
//
// Prices and quantities use an externally certified tick/lot grid. A positive integer
// scale converts tick-lots to settlement atoms. Widen before addition, doubling or
// multiplication. Accumulate doubled atoms in big.Int, publish independent reduced
// big.Rat values, including exact half atoms. Nil means undefined; no rounding occurs.
// Work and output are O(1) in ledger length apart from two O(n) scans. Borrow inputs
// read-only during Measure; retain no input storage. Results are caller-owned; do not
// mutate shared inputs or results concurrently. IsNil is pointer identity only.
//
// # Admission and failure
//
// The first observed failure wins: context, options, row limit, order, quotes, then
// sequence, fill, quantity and fee within each row. Poll cancellation at phase
// boundaries, every 128 rows in both passes and before return. Errors publish nil;
// a successful masked result is not an error. Use errors.Is for classification.
// Nil and empty fill slices both represent an empty known cohort; typed-nil context
// implementations are unsupported. Runtime allocation failure is not a domain error.
//
// # Non-goals
//
// No execution simulation, quote search, causal market-impact inference, fee
// conversion, source reconciliation, cash accounting or position reconstruction.
// impact owns filled-only tick/lot attribution; sweep owns modeled visible-depth
// consumption. Neither can certify this intention's complete execution ledger.
//
// AI-Hints:
//   - Do not fit Q from realized VWAP or extend the horizon to a late confirmation.
//   - Never promote modeled sweep parts to confirmed production fills.
//   - Never convert nil costs to zeros or debit comparative cost again from actual P&L.
package shortfall
