// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile selects the exact point of control and a deterministic contiguous value area.
// This file owns integer threshold rounding and adjacent-bin expansion.
package volumeprofile

import "context"

// targetVolume computes ceil(total*bps/10000) using only representable uint64 operations.
// It rounds the exact target upward rather than applying a floating-point percentage.
// Implementation: split total into quotient and remainder; round the bounded remainder term upward.
// Behavior highlights: q*bps <= total; r*bps+9999 <= 99999999; their sum is <= total.
// Inputs: total in uint64 and admitted bps in [1, FullVolumeBPS].
// Returns: exact target in [0,total], strictly positive when total is positive.
// Errors: none under admitted BPS; all intermediate terms fit their declared type.
// Determinism: exact integer ceiling, including MaxUint64 totals.
// Complexity: Time O(1), Space O(1); no big integers or heap allocation.
// AI-Hints: do not form total*bps, add 9999 to total, or round through float64.
func targetVolume(total, bps uint64) uint64 {
	q, r := total/FullVolumeBPS, total%FullVolumeBPS     // Separate the whole basis-point blocks and remainder.
	return q*bps + (r*bps+FullVolumeBPS-1)/FullVolumeBPS // Exact ceiling, bounded by total.
}

// findPOC selects the lowest index attaining the maximum in the completed histogram.
// A strict greater-than comparison preserves the first maximum in ascending price order.
// Implementation: seed the first bin; scan each index, poll context and replace only on a larger volume.
// Inputs: admitted ctx and a nonempty histogram with positive total (empty-volume bins are allowed).
// Returns: selected index; undefinedBin and ctx.Err() on cancellation.
// Determinism: ascending bin indices, lowest index on every equal-volume maximum.
// Complexity: Time O(B), Space O(1); no sorting or scratch vector.
// AI-Hints: never use >= for replacement; the last maximum is not the canonical POC.
func findPOC(ctx context.Context, volumes []uint64) (int, error) {
	poc := 0 // Seed the first bin so an equal maximum never displaces a lower index.
	// Scan in increasing price order, not in order of trade arrival or volume.
	for i, volume := range volumes {
		if err := poll(ctx, i); err != nil {
			return undefinedBin, err
		}
		if volume > volumes[poc] { // Strict comparison is the lowest-index tie contract.
			poc = i // A genuinely larger completed bin becomes the new point of control.
		}
	}
	return poc, nil
}

// expandValueArea grows a single contiguous interval around the canonical POC.
// The algorithm meets an exact target while preserving every adjacent-bin tie decision.
//
// Implementation:
//   - Stage 1: seed both inclusive endpoints at POC and initialize its covered lots.
//   - Stage 2: while coverage is insufficient, poll context and select one available neighbor.
//   - Stage 3: advance only that endpoint, add its volume and stop as soon as the target is met.
//
// Behavior highlights:
//   - The left neighbor wins every equal-volume comparison, including two zero bins.
//   - A boundary leaves only the other neighbor; short-circuiting prevents invalid indexing.
//   - Each included bin is distinct, so the accumulated sum never exceeds the checked total.
//
// Inputs:
//   - ctx: admitted context; volumes: nonempty exact histogram with representable positive total.
//   - poc: valid canonical POC index; target: exact positive threshold at most total.
//
// Returns:
//   - lo, hi: inclusive bin bounds containing POC and at least the target volume.
//   - On cancellation, both indices are undefinedBin and the error is returned unchanged.
//
// Errors:
//   - ctx.Err() observed at a phase-local polling point; no partial area is published.
//
// Determinism:
//   - Compare only immediate neighbors; larger volume wins, then lower index.
//
// Complexity:
//   - Time O(B) worst case, at most B-1 expansions; Space O(1) additional scratch.
//
// Notes:
//   - Coverage can exceed the target because the last included bin is indivisible.
//   - Full coverage can include a zero-volume tail visited before the last occupied bin.
//
// AI-Hints:
//   - Do not skip empty bins, choose both on ties, sort globally, or switch to a shortest interval.
//   - No extra overflow check is needed for a sum of distinct bins bounded by the admitted total.
func expandValueArea(ctx context.Context, volumes []uint64, poc int, target uint64) (int, int, error) {
	lo, hi := poc, poc       // Stage 1: seed one inclusive interval at the selected POC.
	acc := volumes[poc]      // POC alone may already meet the target.
	last := len(volumes) - 1 // Last admissible neighbor index; no external bin is available.
	// Stage 2: include exactly one distinct neighbor until the exact ceiling is covered.
	for step := 0; acc < target; step++ {
		if err := poll(ctx, step); err != nil {
			return undefinedBin, undefinedBin, err
		}
		// If right is unavailable, a left neighbor must exist while acc < target.
		// Otherwise compare both only when left exists; equality deliberately favors left.
		if hi == last || (lo > 0 && volumes[lo-1] >= volumes[hi+1]) {
			lo--               // Include the immediately lower bin, including a zero-volume tie.
			acc += volumes[lo] // Distinct included bins keep this sum <= the checked total.
		} else {
			hi++               // Include the only right neighbor or the strictly larger right volume.
			acc += volumes[hi] // Advance coverage without dropping empty bins.
		}
	}
	return lo, hi, nil // Stage 3: publish inclusive indices only after reaching the target.
}
