// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information exposes the canonical discrete distribution comparison.
// This file separates admission and result projection from the numerical kernel.
package information

import "context"

// JensenShannon compares two discrete histograms using equal distribution weights.
// Each side is independently normalized; the result measures divergence in nats,
// not distance, absolute event volume, or statistical significance.
// Implementation:
//   - Stage 1: admit context, shape, bin/byte budget, exact left and right totals,
//     then positive total mass on each side.
//   - Stage 2: compute exact cross-product ratios and stable per-bin contributions,
//     accumulating them with full Neumaier compensation in original index order.
//   - Stage 3: check the numerical range and cancellation before publishing one
//     independently owned JSResult.
//
// Behavior highlights:
//   - Proportional counts give exact positive zero, including zero-mass bins.
//   - Equal weights are applied to distributions, not to individual observations.
//   - No smoothing, automatic binning, clipping, or tolerance-based equality.
//
// Inputs:
//   - ctx: usable non-nil context; cancellation is cooperative at phase boundaries
//     and at most every 256 processed bins within a scan.
//   - left, right: read-only aligned integer frequencies; positive equal length,
//     positive independent totals no greater than MaxTotal; individual zeros legal.
//   - maxBins: positive inclusive limit on the common length; no implicit default.
//
// Returns:
//   - *JSResult: exact totals, compensated Nats, detached contributions, first maximum.
//   - error: nil on success; every failure returns a nil result, never a partial trace.
//
// Errors:
//   - ErrNilContext: nil context interface, before all other checks.
//   - ctx.Err(): canceled or expired context at admission or a subsequent poll;
//     a distinct cancellation cause remains discoverable through errors.Is.
//   - ErrShape: empty or unequal lengths.
//   - ErrBudget: nonpositive limit, excessive bins, or unrepresentable output bytes.
//   - ErrExactRange: first offending count, left scan before right scan.
//   - ErrEmptyMass: zero total, after both exact scans; left before right.
//   - ErrNumeric: nonfinite or negative contribution, or invalid final reduction.
//
// Determinism:
//   - Scans use ascending original indices; exact larger share is evaluated first.
//   - Swapping the sides preserves contribution bits and Nats on the same build;
//     a common bin permutation preserves contributions at mapped coordinates,
//     but can change the final rounding and the earliest maximum coordinate.
//   - MaxIndex is the earliest index among equal computed contributions.
//
// Complexity:
//   - Time O(k), Space O(k) for the sole output slice and O(1) working words,
//     including validation, allocation, and publication; k is the common length.
//
// Notes:
//   - Inputs are borrowed only until return; concurrent mutation is unsupported.
//   - Independent calls may share immutable inputs without locks or retained state.
//   - Budget admission checks payload representability, not physical memory availability.
//   - Arbitrary typed-nil custom context implementations are outside the contract.
//
// AI-Hints:
//   - Verify dictionary ID, version, bin order and units before this call; equal
//     lengths cannot establish category identity.
//   - Do not subtract rounded p and q or replace the kernel by entropy subtraction.
//   - A large contribution identifies a bin to investigate, not a causal change.
//     Inspect its original counts and normalized shares for direction; the symmetric
//     contribution itself carries no sign. MaxContribution provides safe lookup.
func JensenShannon(ctx context.Context, left, right []uint64, maxBins int) (*JSResult, error) {
	// Complete resource and exact-count admission before allocating any output.
	leftTotal, rightTotal, err := validate(ctx, left, right, maxBins)
	if err != nil {
		return nil, err // Preserve the original error class and diagnostic location.
	}

	// Delegate all arithmetic and final publication to the single canonical path.
	return reduce(ctx, left, right, leftTotal, rightTotal)
}

// JensenShannonNats returns only the scalar divergence from JensenShannon.
// It is useful for callers that already have aligned histograms and need only
// a scalar report; it deliberately does not introduce a cheaper second kernel.
// Implementation:
//   - Stage 1: pass the explicit context, histograms and bin budget unchanged.
//   - Stage 2: invoke JensenShannon, including its complete validation and trace.
//   - Stage 3: discard the detached trace and return Nats only on success.
//
// Behavior highlights:
//   - Exactly the same arithmetic, error precedence, and cancellation as JensenShannon.
//
// Inputs:
//   - ctx, left, right, maxBins: identical to JensenShannon; no hidden defaults.
//
// Returns:
//   - float64: divergence in nats; zero on failure is not a valid measurement.
//   - error: unchanged canonical error, or nil on success.
//
// Errors:
//   - All categories and originating stages of JensenShannon.
//
// Determinism:
//   - Bit-identical to the canonical Nats on the same inputs and build.
//
// Complexity:
//   - Time O(k), Space O(k) transiently; the full contribution slice is allocated
//     by the canonical operation and becomes unreachable after projection.
//
// Notes:
//   - This is an ergonomic projection, not an allocation-free fast path.
//   - Reuse a successful full result rather than making a second call just for Nats.
//
// AI-Hints:
//   - Check err before using the returned zero. Use JensenShannon instead if
//     contributions, totals or maximum-bin diagnostics will also be needed.
func JensenShannonNats(ctx context.Context, left, right []uint64, maxBins int) (float64, error) {
	// Preserve all admission and numeric laws by using the canonical facade.
	result, err := JensenShannon(ctx, left, right, maxBins)
	if err != nil {
		return 0, err // Zero is only an unused scalar when the error is non-nil.
	}
	return result.Nats, nil // No second reduction or normalization.
}
