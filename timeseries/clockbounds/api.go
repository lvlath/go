// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds exposes explicit causal offset estimation.
// This file owns the canonical computational facade and explicit-cutoff wrapper and the atomic publication gate.
package clockbounds

import "context"

// Estimate computes a conservative remote-minus-local offset envelope at opts.AtNS.
// It consumes only explicitly available evidence from one identified clock pair and epoch.
// Implementation:
//   - Stage 1: admit context, all options and the inclusive complete input budget.
//   - Stage 2: validate every row in original order; count age/RTT dispositions.
//   - Stage 3: rescan admitted rows and intersect exact wide signed intervals.
//   - Stage 4: check both final endpoint ranges, classify and poll before publication.
//
// Behavior highlights:
//   - A future row invalidates the whole call, including stale or slow evidence.
//   - Age precedes RTT; equality at either bound is admitted.
//   - With no accepted probes, return Insufficient, zero endpoints and indices -1.
//   - Conflict outranks Insufficient; nonzero evidence retains both witnesses.
//
// Inputs:
//   - ctx: non-nil context with a usable context.Context implementation.
//   - probes: read-only original delivery-order slice; nil and empty are legal.
//   - opts: explicit local decision, age and RTT in ns, drift in ppb, minimum count.
//
// Returns:
//   - *Result: detached caller-owned scalar evidence on success; nil on every error.
//   - error: nil on success, otherwise first observed failure classifiable via errors.Is.
//
// Errors:
//   - ErrNilContext: absent context interface, before any other admission.
//   - context.Canceled, context.DeadlineExceeded: observed context termination;
//     distinct caller cancellation causes are also preserved.
//   - ErrOptions: policy fields outside their domains; ErrResource: count > MaxProbes.
//   - ErrProbe, ErrFuture, ErrOrder: row shape, availability, delivery order, in that order.
//   - ErrRange: either final endpoint cannot fit int64, after both complete scans.
//
// Determinism:
//   - Two input-order scans; ties retain the earliest original index on each side.
//   - No sort, deduplication, fallback, or system-clock access.
//
// Complexity:
//   - Time O(n), Space O(1), including fixed-width reusable big.Int buffers and scalar result.
//   - Maximum input length MaxProbes; cooperative cancellation every 256 rows in both scans.
//
// Notes:
//   - Borrow the slice until return; concurrent mutation is unsupported.
//   - Independent calls may share read-only input. No references are retained.
//   - Typed-nil custom contexts are unsupported; callers own source/epoch authentication.
//   - A final successful poll is the publication boundary, not a real-time guarantee.
//
// AI-Hints:
//   - Supply only the prefix available at the original decision; never recalibrate history.
//   - Do not interpret a nonempty outer intersection as proof of a feasible global trajectory.
//   - Do not substitute a midpoint or use Bounded alone to admit market events.
func Estimate(ctx context.Context, probes []Probe, opts Options) (*Result, error) {
	// Stage 1: reject inadmissible calls before scanning input or preparing wide arithmetic.
	if err := validateAdmission(ctx, probes, opts); err != nil {
		return nil, err
	}
	// Stage 2: prepare private scalar metadata; nothing is published on a later failure.
	result := Result{
		Status:     Insufficient,
		LowerIndex: missingIndex,
		UpperIndex: missingIndex,
		AtNS:       opts.AtNS,
	}
	// Complete every validation gate before the first interval calculation.
	if err := scanProbes(ctx, probes, opts, &result); err != nil {
		return nil, err
	}
	// Stage 3: reduce accepted evidence; all-rejected rows still receive cancellation polls.
	if err := intersectProbes(ctx, probes, opts, &result); err != nil {
		return nil, err
	}
	// Stage 4: an observed cancellation discards even fully calculated private metadata.
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	// Publish one independent scalar artifact; no input or workspace references escape.
	return &result, nil
}

// EstimateAt estimates the offset at a new explicit cutoff under an existing policy.
// It replaces only AtNS in a value copy of opts; evidence selection remains the caller's responsibility.
// Implementation:
//   - Stage 1: replace AtNS in the local policy copy, without reading or changing probes.
//   - Stage 2: delegate the complete admission, filtering and exact reduction to Estimate.
//   - Stage 3: return the canonical detached result or the original error unchanged.
//
// Behavior highlights:
//   - MaxAgeNS, MaxRTTNS, DriftPPB and MinProbes remain exactly as supplied.
//   - The supplied atNS is authoritative; opts.AtNS is ignored, even if negative.
//   - A future row still rejects the entire call; this wrapper never trims the slice.
//
// Inputs:
//   - ctx: non-nil usable context, with the same cancellation law as Estimate.
//   - probes: read-only original delivery-order prefix from one identified clock pair and epoch.
//   - opts: value-copy policy containing explicit age, RTT, drift and minimum count.
//   - atNS: nonnegative inclusive decision coordinate in local nanoseconds.
//
// Returns:
//   - *Result: detached scalar evidence at atNS; nil on every failure.
//   - error: exactly the error from Estimate with AtNS replaced.
//
// Errors:
//   - Same sentinels, precedence, context errors and distinct causes as Estimate.
//
// Determinism:
//   - Identical to Estimate on the same rows and the replaced policy; no extra context polls.
//
// Complexity:
//   - Time O(n), Space O(1); the wrapper copies only the fixed-size policy.
//
// Notes:
//   - Repeated calls are independent full reductions, not a streaming continuation.
//   - Does not mutate opts or probes, or retrospectively revise earlier results.
//
// AI-Hints:
//   - Use a caller-certified available prefix at each cutoff, not the final archive.
//   - Do not use the wrapper to reissue historical forecasts after newer probes arrive.
func EstimateAt(ctx context.Context, probes []Probe, opts Options, atNS int64) (*Result, error) {
	// Replace the cutoff in the local value copy; the caller's policy stays frozen.
	opts.AtNS = atNS
	// Preserve all validation, arithmetic, context and ownership laws through one facade.
	return Estimate(ctx, probes, opts)
}
