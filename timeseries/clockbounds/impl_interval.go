// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds reduces exact conservative clock-offset intervals.
// This file owns wide integer arithmetic, deterministic extrema and publication status.
package clockbounds

import (
	"context"
	"math/big"
)

// intervalWorkspace owns all temporary wide integers and both running extrema.
// It is local to one call and must not be copied after its first arithmetic operation.
// Width bound: durations have at most 63 bits, rate at most 30 bits; products
// use at most 93 bits. Endpoint magnitudes are below 3*MaxInt64, hence at most
// 65 magnitude bits (plus sign). A fixed number of bounded-width buffers gives O(1) auxiliary space.
// AI-Hints: Never narrow a per-probe endpoint or share these mutable buffers between calls.
type intervalWorkspace struct {
	scale, rate, one   big.Int // Immutable widened policy operands.
	at, sent, received big.Int // Local clock coordinates.
	stamp, quantum     big.Int // Remote clock coordinates.
	duration, product  big.Int // Separate receivers avoid multiply operand aliasing.
	drift, remainder   big.Int // Reusable quotient and exact rounding evidence.
	lower, upper       big.Int // Current wide signed endpoints.
	lowerMax, upperMin big.Int // Independent copies of the winning endpoints.
}

// init widens the fixed operands once before processing the first accepted row.
// It changes only a private workspace and retains no caller references.
// Implementation:
//   - Stage 1: convert denominator, rate, unit increment and decision coordinate exactly.
//   - Stage 2: retain the widened constants for reuse by every accepted probe.
//
// Inputs:
//   - opts: validated, immutable policy; w: private workspace before its first accepted row.
//
// Returns:
//   - No public value; the workspace's invariant operands are initialized.
//
// Determinism:
//   - Exact integer conversions in a fixed order; no arithmetic depends on machine time.
//
// Complexity:
//   - Time O(1), Space O(1) for a fixed number of bounded-width operands.
//
// Notes:
//   - No shared cache; subsequent rows reuse these values without changing them.
//
// AI-Hints:
//   - Do not retain a workspace across independent estimates or change its fixed operands.
func (w *intervalWorkspace) init(opts Options) {
	// All policy conversions are exact; uint32 fits uint64 without narrowing.
	w.scale.SetInt64(ppbScale)
	w.rate.SetUint64(uint64(opts.DriftPPB))
	w.one.SetInt64(1)
	w.at.SetInt64(opts.AtNS)
}

// calculate constructs a single outer envelope in the wide signed domain.
// Full send-to-decision duration is used on both sides, without double-counting RTT.
// Implementation:
//   - Stage 1: widen all four coordinates, then subtract send from decision in wide storage.
//   - Stage 2: form the exact drift product; divide with remainder and round outward.
//   - Stage 3: derive the inclusive lower and upper endpoints in separate buffers.
//
// Behavior highlights:
//   - QuoRem is exact for nonnegative operands, and a nonzero remainder adds one ns.
//   - A signed endpoint may be outside int64 without being an error here.
//
// Inputs:
//   - p: structurally admitted, filter-accepted probe; w: initialized private workspace.
//
// Returns:
//   - lower and upper in reusable internal buffers, valid until the next calculation.
//
// Errors:
//   - None; admission ensures a positive denominator and valid arithmetic domains.
//
// Determinism:
//   - Fixed integer operation order; no transport-symmetry or floating-point assumptions.
//
// Complexity:
//   - Time O(1), Space O(1) under the fixed input-width bound.
//
// Notes:
//   - Keep product and quotient receivers separate from input operands to retain scratch capacity.
//
// AI-Hints:
//   - Do not add quantum before widening or replace the remainder test by float rounding.
func (w *intervalWorkspace) calculate(p Probe) {
	// Widen every coordinate before interval arithmetic, including the quantum.
	w.sent.SetInt64(p.SentNS)
	w.received.SetInt64(p.ReceivedNS)
	w.stamp.SetInt64(p.StampNS)
	w.quantum.SetInt64(p.QuantumNS)

	// Admission guarantees a nonnegative duration and rate, so QuoRem truncates down.
	w.duration.Sub(&w.at, &w.sent)
	w.product.Mul(&w.duration, &w.rate)
	w.drift.QuoRem(&w.product, &w.scale, &w.remainder)
	// A positive remainder requires exactly one additional nanosecond of allowance.
	if w.remainder.Sign() != 0 {
		w.drift.Add(&w.drift, &w.one)
	}

	// L = Stamp - Received - d. Signed wide subtraction permits negative offsets.
	w.lower.Sub(&w.stamp, &w.received)
	w.lower.Sub(&w.lower, &w.drift)

	// U = Stamp + Quantum - 1 - Sent + d. The inclusive bucket may exceed int64.
	w.upper.Add(&w.stamp, &w.quantum)
	w.upper.Sub(&w.upper, &w.one)
	w.upper.Sub(&w.upper, &w.sent)
	w.upper.Add(&w.upper, &w.drift)
}

// intersectProbes reduces all accepted intervals after complete admission.
// It retains the earliest original witness independently for each extremum.
// Implementation:
//   - Stage 1: poll and classify every original row, lazily preparing wide operands.
//   - Stage 2: calculate accepted envelopes and update the two independent extrema.
//   - Stage 3: distinguish absent evidence, enforce publication range, then classify status.
//
// Behavior highlights:
//   - Intermediate overflow beyond int64 and early conflicts never terminate reduction.
//   - Equal extrema retain the first original witness; range checks apply to conflicts too.
//
// Inputs:
//   - ctx: admitted context; probes and opts: fully validated, unchanged evidence and policy.
//   - result: private complete counters, initial Insufficient status and absent witnesses.
//
// Returns:
//   - error: nil with finalized private result metadata; the facade alone publishes it.
//
// Errors:
//   - Observed cancellation or ErrRange for either final endpoint outside int64.
//
// Determinism:
//   - Original-order scan, strict extrema comparisons, no early conflict exit.
//
// Complexity:
//   - Time O(n), Space O(1), with no retained row-sized workspace.
//
// Notes:
//   - Rejected rows count toward polling; all-rejected input never initializes wide operands.
//
// AI-Hints:
//   - Do not skip the second pass for all-rejected nonempty inputs; its polling is observable.
func intersectProbes(ctx context.Context, probes []Probe, opts Options, result *Result) error {
	var w intervalWorkspace // All wide buffers belong to this invocation only.
	for i, p := range probes {
		// Poll before every block, including blocks containing only rejected rows.
		if i%pollInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// Reapply the single admission policy without allocating a mask or index slice.
		if classifyProbe(p, opts) != probeUsed {
			continue
		}
		// Delay workspace initialization until there is actual numerical evidence.
		if result.LowerIndex == missingIndex {
			w.init(opts)
		}
		w.calculate(p)
		// Strict comparisons keep the first witness; Set copies mutable big.Int digits.
		if result.LowerIndex == missingIndex || w.lower.Cmp(&w.lowerMax) > 0 {
			w.lowerMax.Set(&w.lower)
			result.LowerIndex = i
		}
		if result.UpperIndex == missingIndex || w.upper.Cmp(&w.upperMin) < 0 {
			w.upperMin.Set(&w.upper)
			result.UpperIndex = i
		}
	}

	// No accepted evidence means no numerical range exists to check or publish.
	if result.Used == 0 {
		return nil // The facade initialized Insufficient and absent witnesses.
	}
	// Range checks apply to the final intersection endpoints, even for conflicts.
	if !w.lowerMax.IsInt64() || !w.upperMin.IsInt64() {
		return ErrRange
	}
	// Both narrowing operations are now exact and cannot truncate an endpoint.
	result.LowerNS = w.lowerMax.Int64()
	result.UpperNS = w.upperMin.Int64()

	// An already contradictory cohort cannot become merely insufficient by raising its minimum.
	switch {
	case result.LowerNS > result.UpperNS:
		result.Status = Conflict
	case result.Used < opts.MinProbes:
		result.Status = Insufficient
	default:
		result.Status = Bounded // Includes a legitimate zero-width intersection.
	}
	return nil
}
