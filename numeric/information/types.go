// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package information defines exact-count limits and detached result artifacts.
// This file owns the immutable numerical policy and nil-safe result accessors.
package information

// MaxTotal is the inclusive maximum mass of either histogram.
// Every admitted integer count and total converts exactly to binary64; a
// normalized ratio need not be exactly representable. Bounding each side at
// 2^53 also bounds the cross-products to 107 bits and their sum to 108 bits.
const MaxTotal uint64 = 1 << 53

const (
	// seriesLimit selects the even-power expansion where cancellation dominates.
	// The inclusive 1/8 boundary keeps the ten-term remainder negligible.
	seriesLimit = 1.0 / 8
	// seriesTerms fixes the ascending number of even-power terms.
	seriesTerms = 10
	// reductionULPs counts units of epsilon at one in the absolute upper allowance.
	// This is not a tolerance for classifying equality or negative contributions.
	reductionULPs = 64
	// binary64Epsilon is the spacing immediately above one (2^-52).
	binary64Epsilon = 0x1p-52
	// pollStride is the maximum logical bin work between polls within a scan.
	pollStride = 256
	// floatBytes is the payload size of one float64 contribution on all Go targets.
	floatBytes = 8
	// wordBits is the width of each limb in the wide integer arithmetic.
	wordBits = 64
	// leftSide identifies the first histogram in exact admission diagnostics.
	leftSide = "left"
	// rightSide identifies the second histogram in exact admission diagnostics.
	rightSide = "right"
)

// JSResult holds the equal-weight discrete divergence and its per-bin explanation.
// It owns the published contribution buffer independently of both inputs and future calls.
// Implementation:
//   - Stage 1: admit exact independent total masses.
//   - Stage 2: compute one contribution per original bin and track the first maximum.
//   - Stage 3: finalize the compensated Nats and publish the detached artifact.
//
// Behavior highlights:
//   - A successful result has positive exact totals, finite nonnegative contributions,
//     and a finite Nats within [0, ln(2)+64*2^-52].
//   - An existing zero contribution is distinct from an absent index.
//
// Inputs: created by JensenShannon; exported fields may be read by the owner.
// Returns: one result with k contributions; nil denotes absence on failure.
// Errors: none from accessors; creation errors are returned by JensenShannon.
// Determinism: original index order and earliest computed maximum on ties.
// Complexity: Space O(k) for the contribution buffer, O(1) scalar metadata.
// Notes:
//   - The zero value is non-nil but has no bins and is not a validated result.
//   - Mutating Contributions or other fields may invalidate the reported summary.
//   - Read-only concurrent access is safe; the caller serializes its own mutations.
//
// AI-Hints:
//   - MaxIndex identifies a coordinate in the caller's dictionary, not causality.
//   - Do not reconstruct Nats using a naive sum of the rounded trace.
type JSResult struct {
	// LeftTotal is the exact mass of the first input before normalization.
	// On success it is in [1, MaxTotal] and is not an effective sample weight.
	LeftTotal uint64
	// RightTotal is the exact mass of the second input before normalization.
	// On success it is in [1, MaxTotal]; it need not equal LeftTotal.
	RightTotal uint64
	// Nats is the complete compensated divergence in natural-log units.
	// It is finite and nonnegative; the documented upper allowance is not clipped.
	Nats float64
	// Contributions stores one finite nonnegative value for each original bin.
	// This detached slice belongs to the caller; mutation can invalidate Nats/MaxIndex.
	Contributions []float64
	// MaxIndex identifies the earliest maximum among the computed contributions.
	// It is in [0,len(Contributions)) on success, including zero for an all-zero trace.
	MaxIndex int
}

// IsNil reports whether the result pointer is nil, including typed-nil interfaces.
// It satisfies the structural nilability contract without reading any field.
// Implementation: compare the receiver pointer directly with nil.
// Behavior highlights: a zero-value but non-nil JSResult is not considered nil.
// Inputs: r may be nil or non-nil.
// Returns: bool, true exactly when the receiver is nil.
// Errors: none; no dereference or mutation.
// Determinism: depends only on receiver identity.
// Complexity: Time O(1), Space O(1).
// Notes: this is not a validity, shape, or successful-computation predicate.
// AI-Hints: use IsNil for typed-nil interfaces; do not use Nats==0 as a nil test.
func (r *JSResult) IsNil() bool {
	return r == nil // Structural interface conformance requires no core import.
}

// Contribution retrieves a scalar by its original bin index.
// The boolean flag distinguishes a defined zero from an absent coordinate.
// Implementation:
//   - Stage 1: check nil receiver and index bounds before accessing the slice.
//   - Stage 2: copy the scalar value from the existing bin.
//   - Stage 3: report presence without modifying the artifact.
//
// Behavior highlights: negative indices and the end-exclusive bound are absent.
// Inputs: i is a zero-based coordinate in the original aligned dictionary.
// Returns: (+0,false) for nil/out of range; (value,true) for a present bin.
// Errors: none; absence is represented by the flag, not a sentinel error.
// Determinism: direct index lookup, without re-evaluating arithmetic.
// Complexity: Time O(1), Space O(1).
// Notes: concurrent reads require no concurrent caller mutation. The returned
// scalar is a copy; it does not alias the result slice.
// AI-Hints: do not use the numeric zero alone to infer absence; always inspect ok.
func (r *JSResult) Contribution(i int) (float64, bool) {
	if r == nil || i < 0 || i >= len(r.Contributions) {
		return 0, false // No existing coordinate, even if the numeric default is zero.
	}
	return r.Contributions[i], true // A legitimate zero remains present.
}

// Compile-time structural check of the shared nilability convention.
var _ interface{ IsNil() bool } = (*JSResult)(nil)
