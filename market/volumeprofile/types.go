// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile defines exact execution units, explicit grid policy and detached result metadata.
// This file establishes the public ownership, readiness and nilability boundaries.
package volumeprofile

const (
	// MaxBins bounds the number of price intervals in an admitted profile.
	// A uint64 histogram at this limit contains exactly 512 KiB of bin payload.
	MaxBins = 65536

	// FullVolumeBPS denotes a coverage target of exactly 100 percent.
	// It is also the denominator of the integer basis-point representation.
	FullVolumeBPS = 10000

	// StandardValueAreaBPS denotes the explicit 70-percent coverage preset.
	// Compute70Percent selects it; Compute never substitutes it for invalid BPS.
	StandardValueAreaBPS = 7000

	// MethodTradeBinsV1 identifies the exact fixed-grid execution aggregation method.
	// The identifier does not certify source completeness or exchange provenance.
	MethodTradeBinsV1 = "trade-bins-v1"

	// ReasonNoVolume identifies a successful result with no executed lots.
	// It is a readiness status, not an error and not proof of feed completeness.
	ReasonNoVolume = "no_volume"

	// pollInterval bounds the number of loop iterations between context checks.
	pollInterval = 1024

	// undefinedBin marks POC, VAL and VAH when no positive volume is present.
	// Consumers must check Valid before indexing the histogram.
	undefinedBin = -1
)

// Trade represents one executed record on the instrument's exact integer grid.
// The caller's ingestion adapter fixes the signed tick and indivisible lot units.
//
// Implementation:
//   - Stage 1: Compute admits every price in the selected fixed grid, including zero lots.
//   - Stage 2: the checked accumulator adds the record's lots to exactly one bin and the total.
//   - Stage 3: the completed histogram, not the individual record, supplies POC and VA.
//
// Behavior highlights:
//   - Negative and zero ticks are storage-valid, and zero lots are not a missing-price sentinel.
//   - Duplicate records are counted as supplied; no execution identity is stored or inferred.
//
// Inputs:
//   - PriceTick: any int64 in the caller's exact price-coordinate unit.
//   - VolumeLots: any uint64 count of indivisible executed-volume units.
//
// Returns:
//   - Trade is a value-only record; Compute reads it without retaining or mutating the input slice.
//
// Errors:
//   - ErrRange: the price is outside the selected grid, even for a zero-lot record.
//   - ErrOverflow: the mathematical combined bin or total exceeds uint64.
//
// Determinism:
//   - Exact nonnegative sums are invariant to input permutations and same-tick lot subdivision.
//
// Complexity:
//   - Time O(1) per record per pass; Space O(1) per stored Trade.
//
// Notes:
//   - Venue, instrument, timestamp, execution identity, revisions and unit conversions are external.
//
// AI-Hints:
//   - Normalize exact decimal prices and volumes before ingestion; never truncate rounded floats.
//   - Deduplicate exchange trade IDs outside this package; zero lots still require a valid price.
type Trade struct {
	PriceTick  int64  // Signed price in ticks of the agreed instrument grid.
	VolumeLots uint64 // Executed volume in indivisible lots.
}

// Options defines a uniform fixed half-open price grid and an exact value-area target.
// All four parameters are explicit; Options{} is invalid and no data-dependent default is applied.
//
// Implementation:
//   - Stage 1: validate positive width, bounded bin count and coverage numerator in order.
//   - Stage 2: admit the mathematical exclusive upper endpoint in widened unsigned coordinates.
//   - Stage 3: use the frozen grid for price admission, projection and exact threshold calculation.
//
// Behavior highlights:
//   - The interval is [MinTick, MinTick+Bins*TicksPerBin); shared boundaries enter the higher bin.
//   - The mathematical span may exceed MaxInt64, but the exclusive endpoint must fit int64.
//   - Preset facades explicitly choose only the BPS policy; Compute does not substitute defaults.
//
// Inputs:
//   - MinTick: inclusive signed tick origin.
//   - TicksPerBin: positive integer width in the same tick unit.
//   - Bins: number of uniform bins, from 1 through MaxBins.
//   - ValueAreaBPS: integer numerator in [1, FullVolumeBPS]; 7000 means 70 percent.
//
// Returns:
//   - The options value is copied by value; no caller-owned pointer or mutable slice is retained.
//
// Errors:
//   - ErrInvalidOption: any invalid width, bin count or BPS.
//   - ErrOverflow: the exact mathematical upper tick is not representable as int64.
//
// Determinism:
//   - Geometry and coverage are independent of trade order, future prices and source timestamps.
//
// Complexity:
//   - Time O(1), Space O(1) for validation and a single BinBounds query.
//
// Notes:
//   - Persist original options alongside the result; no physical price or volume units are inferred.
//
// AI-Hints:
//   - Freeze the grid and observation/availability policy before evaluating a historical decision.
//   - Use BinBounds to decode endpoints, not a signed index-times-width product.
type Options struct {
	MinTick      int64 // Inclusive lower price boundary, in ticks.
	TicksPerBin  int64 // Positive price width, in ticks.
	Bins         int   // Number of bins, from 1 to 65536 inclusive.
	ValueAreaBPS int   // Target basis points, from 1 to 10000 inclusive.
}

// Result contains the exact executed-volume histogram and its contiguous value area.
// POC, VAL and VAH are zero-based bin indices in the original Options, never raw price ticks.
//
// Implementation:
//   - Stage 1: accumulate the exact histogram and total in newly allocated caller-detached storage.
//   - Stage 2: retain undefined indices for zero total; otherwise choose POC and expand the VA.
//   - Stage 3: publish all related fields only after successful arithmetic and cancellation checks.
//
// Behavior highlights:
//   - len(BinVolumes) == Bins; the exact sum of bins equals TotalVolume.
//   - Positive total: Valid=true, Reason="", 0 <= VAL <= POC <= VAH < Bins.
//   - Zero total: Valid=false, Reason=ReasonNoVolume, POC=VAL=VAH=-1, all bins zero.
//   - MethodID equals MethodTradeBinsV1 on every successful calculation, including no-volume.
//
// Inputs:
//   - Compute and the preset facades produce this artifact from admitted exact ticks, lots and options.
//
// Returns:
//   - A non-nil *Result with a non-nil independently owned histogram on every successful call.
//   - Every error returns a nil *Result; no incomplete histogram or partial indices are published.
//
// Errors:
//   - Result itself is not an error carrier; classify computation failures with errors.Is.
//
// Determinism:
//   - Bins are in ascending price order; the lowest index wins POC ties and the left wins VA ties.
//   - Successful metadata and exact sums are invariant to input permutations in the admitted domain.
//
// Complexity:
//   - Space O(Bins) for the owned histogram and O(1) scalar metadata; IsNil takes O(1) time/space.
//
// Notes:
//   - Caller owns the result and may mutate it; the package retains no reference.
//   - Caller mutations can invalidate invariants; concurrent mutation requires synchronization.
//   - The zero value is not a computed result; IsNil is safe for nil receivers but does not validate data.
//
// AI-Hints:
//   - Check Valid before using indices; a successful no-volume result is not nil or a zero price.
//   - Retain original Options and physical units; Result does not contain coordinate provenance.
//   - Decode POC/VAL/VAH with Options.BinBounds; use the exclusive upper tick of VAH.
//   - Merge compatible bin volumes and recompute the area; never average POC or VA indices.
type Result struct {
	BinVolumes  []uint64 // Detached volumes in increasing price order.
	TotalVolume uint64   // Exact sum of all input lots.
	POC         int      // Lowest index with maximum volume, or -1.
	VAL         int      // Inclusive lower VA index, or -1.
	VAH         int      // Inclusive upper VA index, or -1.
	Valid       bool     // True exactly when TotalVolume > 0.
	Reason      string   // Empty on positive volume; "no_volume" otherwise.
	MethodID    string   // "trade-bins-v1" for every computed result.
}

// IsNil reports whether the result pointer is nil, including inside an interface.
// It implements the core.Nilable method contract without importing core or reading result fields.
//
// Implementation:
//   - Stage 1: compare the receiver pointer directly with nil.
//   - Stage 2: return the comparison without dereferencing or inspecting readiness.
//
// Behavior highlights:
//   - A typed-nil *Result is nil; a non-nil zero-value or no-volume result is not nil.
//
// Inputs:
//   - r: optional *Result receiver, including nil or caller-modified results.
//
// Returns:
//   - bool: true exactly when r == nil; independent of Valid and Reason.
//
// Errors:
//   - None; a nil receiver is supported.
//
// Determinism:
//   - Pure pointer comparison with no data-dependent traversal or side effects.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation or reflection.
//
// Notes:
//   - This method is not a result-integrity check or a publication-readiness check.
//
// AI-Hints:
//   - Use Valid to classify a successfully computed zero-volume profile.
//   - Use errors.Is for failed calls; do not substitute nilability for error handling.
func (r *Result) IsNil() bool {
	return r == nil // Do not dereference the receiver, including typed nil.
}
