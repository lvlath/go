// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information computes equal-weight discrete Jensen-Shannon divergence
// in nats from aligned integer histograms, with detached per-bin contributions.
//
// # Domain and mathematical contract
//
// Each input is a positive-length count vector over the same caller-owned
// dictionary. Both exact totals must be positive and at most MaxTotal (2^53).
// Independent normalization gives p_i=a_i/A and q_i=b_i/B, with mixture
// m_i=(p_i+q_i)/2. The contribution is one half of p_i*ln(p_i/m_i)
// plus q_i*ln(q_i/m_i); zero-mass terms use the continuous limit zero.
// The sum is theoretically in [0, ln(2)]. The natural logarithm fixes units to
// nats. This is a divergence, not its square root or a hypothesis-test statistic.
//
// # Numerical policy
//
// Exact 107-bit products and their 108-bit sum preserve differences between
// rounded-equal shares. Exact proportional equality gives positive zero.
// A one-sided bin uses (p_i+q_i)*ln(2)/2, and two empty masses give positive zero.
// For positive unequal shares, d is the exact cross-product difference divided
// by the sum after prescribed binary64 conversion. The inclusive d<=1/8 branch
// uses ten even-power terms, scaled by (p_i+q_i)/2. The other branch evaluates
// direct logarithms of positive shares, larger exact share first. Full Neumaier
// compensation reduces contributions in ascending index order. Invalid negative
// or nonfinite contributions or a total outside [0, ln(2)+64*2^-52] are rejected.
// Within that allowance the computed result is returned unchanged except for
// canonical positive zero. No smoothing, tolerance equality or clipping is used.
//
// # Admission, errors and ownership
//
// JensenShannon validates context, shape, bin/byte budget, exact left and right
// counts, and positive totals in that order, then computes and checks the result.
// Cancellation is cooperative before phases, every 256 bins in each scan and
// before publication. Context class and a distinct cause are preserved.
// A failure returns a nil JSResult. Use errors.Is with the six sentinels;
// exact-range diagnostics identify the first offending side and index.
// JensenShannonNats is only a scalar projection of the complete canonical call;
// its zero on error is not a measurement and it retains the same allocation cost.
// Contribution distinguishes an absent index from a valid zero. MaxContribution
// safely projects the recorded first maximum without a second scan; an absent
// maximum returns (-1,+0,false). IsNil follows the shared structural nilability
// convention. The zero-value result is not
// a successful computation. Inputs are borrowed during the call, not retained;
// caller-owned contributions are detached from all future calls. Mutating the
// exported fields may invalidate the summary. Parallel calls may share stable
// read-only inputs, but must not race with caller mutation.
//
// # Interpretation and composition
//
// A common coarsening of the original dictionary cannot increase the exact
// mathematical divergence; rounding may perturb the last bits. A simultaneous
// permutation maps each contribution to its new coordinate but can change the
// reduction's final rounding and the earliest tie index. A one-sided permutation
// is a semantic alignment error that the count-only API cannot detect.
// Retain exact window masses, bin identities, normalized direction and mask
// denominators. The contribution is symmetric and cannot report increase versus
// decrease by itself. A valid zero is not evidence of sufficient sample size.
// The caller defines empirical thresholds and checks them on independent data.
// asof can supply availability statuses and forecastscore can score matured
// common rows; cusum monitors chronological residual evidence. Those are
// caller-side artifact flows, not dependencies of this numerical kernel.
//
// # Complexity, scope and non-goals
//
// Time O(k), O(1) working words, O(k) output storage for one contribution slice.
// The explicit budget is a bin/representability limit, not a physical memory quota.
// Unlike numeric/stats, this operation compares discrete probability measures,
// not sample moments. Unlike price/oscillator divergence detection, it does not
// identify price extrema. No graph, matrix, automatic binning, density estimation,
// model fitting, confidence calculation or alarm/retraining policy is required.
//
// AI-Hints:
//   - Verify dictionary identity, schema version, bin boundaries and order before
//     comparison. A one-sided permutation cannot be detected by naked counts.
//   - Keep missingness distributions separate from feature distributions measured
//     on agreed admissible observations; retain the original scheduled denominator.
//   - Never replace exact cross-product equality with rounded-share equality, or
//     treat a valid zero contribution as an absent bin.
package information
