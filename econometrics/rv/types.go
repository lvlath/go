// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv defines scheduled return and variation artifacts.
// This file owns public carriers, numeric constants and nil-safe access.
package rv

const (
	// MaxRows bounds the scheduled input length.
	// Warmup and missing rows count toward this limit.
	MaxRows = 1 << 20
	// Method identifies the fixed uncorrected mathematical and rounding policy.
	// Persist it with feature and target provenance.
	Method = "rolling-rv-bpv-uncorrected-v1"
	// rowPoll bounds the number of input rows between context checks.
	// It applies to both full admission and window calculation.
	rowPoll = 128
	// rootPoll bounds exact root comparisons between context checks.
	// It does not express a wall-clock cancellation deadline.
	rootPoll = 16
	// fractionBits counts explicit IEEE binary64 significand bits.
	// The implicit leading bit is present only for normal values.
	fractionBits = 52
	// exponentMask selects the eleven encoded exponent bits, without the sign.
	exponentMask = 0x7ff
	// hiddenBit is the implicit leading bit of a normal significand.
	hiddenBit = uint64(1) << fractionBits
	// fractionMask selects the explicit significand bits without sign or exponent.
	fractionMask = hiddenBit - 1
	// returnUnitScale is the absolute exponent of the minimum positive binary64.
	// Every finite magnitude is an integer multiple of 2^-1074.
	returnUnitScale = 1074
	// productScale is twice returnUnitScale: both rolling sums represent exact
	// integers multiplied by 2^-2148, even for products below binary64 range.
	productScale = 2 * returnUnitScale
	// coefficient is the exact binary64 nearest to pi/2.
	// It is an untyped exact dyadic constant, applied once to each ready C.
	coefficient = 0x1.921fb54442d18p+0
	// coefficientScale is the reduced dyadic denominator exponent of c.
	// The 53-bit significand ends in three zero bits, so the denominator is 2^(52-3).
	coefficientScale = 49
	// coefficientNumerator is the exact integer c*2^49, not a second approximation.
	// SetUint64 checks representability and integrality of this constant at compile time.
	coefficientNumerator = coefficient * (1 << coefficientScale)
	// midpointScale multiplies A by four for exact squared-midpoint comparisons.
	midpointScale = 2
	// minimumWindow requires at least one adjacent pair in a complete window.
	minimumWindow = 2
	// pointBytesBound bounds Point payload on supported Go architectures.
	// It is 56 bytes on amd64 and conservative on 32-bit architectures.
	pointBytesBound = 56
	// Witness names identify the original input or publication field.
	// Error classification remains exclusively sentinel-based.
	fieldEnd = "EndNS"
	// fieldReturn identifies the finite observed-return domain.
	fieldReturn = "LogReturn"
	// fieldVariance identifies the first ready publication range check.
	fieldVariance = "Variance"
	// fieldBipower identifies the independently representable B publication.
	fieldBipower = "Bipower"
)

// Observation represents one scheduled return interval or explicit gap.
// The caller owns source availability and session policy.
// Implementation: Compute validates EndNS before reading an observed payload.
// Behavior highlights: Reset clears history before this row; Valid=false ignores LogReturn.
// Inputs: one closed interval in a caller-supplied nonnegative time scale.
// Returns: a value carrier without shared storage.
// Errors: Compute reports ErrGrid or ErrNonFinite at the original index.
// Determinism: input order defines adjacency; no resampling or sorting.
// Complexity: O(1) storage.
// Notes: a zero Observation is not an admitted row because EndNS is zero.
// AI-Hints: a missing price invalidates both adjacent return intervals.
type Observation struct {
	// EndNS closes the interval (EndNS-CadenceNS, EndNS].
	// The first endpoint must be at least CadenceNS; gaps cannot relax the grid.
	EndNS int64
	// LogReturn is a natural-log return in decimal fractions.
	// It must be finite only when Valid is true; signed zeros are legitimate returns.
	LogReturn float64
	// Valid distinguishes an observed zero from an absent return.
	// False clears the segment and ignores LogReturn even when it is NaN or infinity.
	Valid bool
	// Reset discards history before processing this row.
	// A simultaneously valid row starts the new segment at Count=1.
	Reset bool
}

// Options fixes the grid and trailing return count.
// Its zero value is invalid; no hidden defaults apply.
// Implementation: Compute validates both fields before reading the input.
// Behavior highlights: Window can exceed MaxRows and len(rows), up to MaxInt.
// Inputs: cadence in nanoseconds, window in consecutive return counts.
// Returns: value-copied policy metadata in VariationResult.
// Errors: ErrOptions when either field violates its lower bound.
// Determinism: no inferred cadence or automatically adjusted window.
// Complexity: O(1) storage; no allocation by Window.
// AI-Hints: never multiply Window by CadenceNS without a separate checked duration policy.
type Options struct {
	// CadenceNS is the positive interval length in nanoseconds.
	// The grid is relative to its first endpoint, not an inferred epoch.
	CadenceNS int64
	// Window is the number of consecutive returns, at least two.
	// It may exceed len(rows) and MaxRows; no storage is allocated by its value.
	Window int
}

// Status classifies readiness independently of numeric output.
// Zero is not a published status.
// Implementation: Compute classifies the current contiguous count after gap/reset processing.
// Behavior highlights: Ready may legitimately contain four zeros.
// Complexity: O(1) storage.
// AI-Hints: use the status, not nonzero variance, as the readiness mask.
type Status uint8

const (
	// Gap marks an invalid observation and empty history.
	// Count is zero and all four numerical fields are positive zero.
	Gap Status = 1
	// Warmup marks a valid but incomplete trailing window.
	// Count is in [1,Window-1]; the zero fields are not measured variation.
	Warmup Status = 2
	// Ready marks a complete window with independently rounded values.
	// Count equals Window, and a fully observed zero window is legitimate.
	Ready Status = 3
)

// Point records one original scheduled coordinate and its trailing window.
// All numeric fields are positive zero unless Ready; Ready may also contain zero.
// Implementation: carry EndNS, saturate Count at Window, and round ready fields independently.
// Behavior highlights: Bipower is not constrained by Variance; only PositiveExcess is clamped.
// Inputs: an admitted return grid and one exact trailing window.
// Returns: scalar values; At copies the complete point by value.
// Errors: a failed publication returns no VariationResult, never a partly filled Point.
// Determinism: original coordinate and nearest-even rounding, including subnormals.
// Complexity: O(1) storage (56 bytes on amd64).
// Notes: the published endpoint is not proof of data availability at that time.
// AI-Hints: Volatility is the exact sum's root, not the published Variance's root.
type Point struct {
	// EndNS copies the input endpoint.
	// It is a scheduled coordinate, not a source-availability timestamp.
	EndNS int64
	// Count is the consecutive valid count saturated at Window.
	// The most recent reset or invalid row bounds the admitted history.
	Count int
	// Status distinguishes gap, warmup and ready states.
	// Consumers must check it before interpreting the four numeric fields.
	Status Status
	// Variance is the uncentered sum of squared log returns.
	// It is in squared fractions, without division by Window or annualization.
	Variance float64
	// Volatility is the independently rounded exact square root of that sum.
	// It is in fractions and can be nonzero even when Variance rounded to zero.
	Volatility float64
	// Bipower is the uncorrected coefficient times the adjacent absolute products.
	// It may exceed Variance and is never clamped to that field.
	Bipower float64
	// PositiveExcess is the independently rounded positive part of exact A-B.
	// It cannot be reconstructed by subtracting the two published statistics.
	PositiveExcess float64
}

// VariationResult owns one detached point per input row.
// A zero result has no accessible points; failures return nil instead.
// Implementation: Compute allocates and fills the detached slice before publishing it.
// Behavior highlights: all scheduled rows survive; Options is copied by value.
// Returns: caller-owned Points with no aliases into the input or private scratch.
// Errors: At and Last report ErrNilResult or ErrIndex; Compute errors publish nil.
// Determinism: point indices and timestamps match input order exactly.
// Complexity: O(n) retained output, O(1) access.
// Notes: copying VariationResult by value aliases Points; synchronize concurrent mutation.
// AI-Hints: preserve the status mask when joining features and matured targets.
type VariationResult struct {
	// Options copies the admitted grid and window.
	// It is descriptive metadata; mutating it does not recompute the points.
	Options Options
	// Points belongs to the caller and does not alias input observations.
	// A shallow copy of the enclosing result shares this slice with the original.
	Points []Point
}

// IsNil reports whether the receiver is absent.
// It supports nil-safe result inspection in constant time without allocation.
// Implementation:
//   - Stage 1: compare the receiver pointer without dereferencing it.
//   - Stage 2: return the boolean without accessing Points or Options.
//
// Behavior highlights: recognizes typed nil pointers behind a structural interface.
// Returns: true exactly when r==nil; a non-nil zero result is not nil.
// Errors: none.
// Determinism: pointer comparison only.
// Complexity: O(1) time and space.
// AI-Hints: nilness does not certify successful computation or validate Points.
func (r *VariationResult) IsNil() bool { return r == nil }

// Structural conformance avoids importing the graph storage package.
var _ interface{ IsNil() bool } = (*VariationResult)(nil)

// At returns a detached value at the original index.
// It rejects nil receivers and out-of-range indices before accessing storage.
// Implementation:
//   - Stage 1: reject a nil receiver before inspecting any fields.
//   - Stage 2: validate i against the current caller-owned slice length.
//   - Stage 3: copy the scalar point, preserving status and every float bit.
//
// Behavior highlights: zero-value result has no accessible index; Gap is not an error.
// Inputs: i is a zero-based index into the current caller-owned Points.
// Returns: a scalar copy or zero Point on error.
// Errors: ErrNilResult, then ErrIndex; no partial point.
// Determinism: exact scalar copy, including published float bits.
// Complexity: O(1) time and space. Concurrent caller mutation is unsupported.
// Notes: returned Point does not alias the result slice.
// AI-Hints: do not interpret Warmup or Gap fields as measured zero variation.
func (r *VariationResult) At(i int) (Point, error) {
	// Check receiver before len(Points), which would dereference a nil pointer.
	if r == nil {
		return Point{}, ErrNilResult
	}
	// The caller may have shortened or replaced Points after successful computation.
	if i < 0 || i >= len(r.Points) {
		return Point{}, ErrIndex
	}
	return r.Points[i], nil
}

// Last returns the final scheduled point of an already computed result.
// It provides a nil-safe snapshot without rescanning or looking for stale Ready data.
//
// Implementation:
//   - Stage 1: reject a nil receiver before reading the slice length.
//   - Stage 2: delegate the final index to At, including the empty-result case.
//   - Stage 3: return the detached point or the unchanged access error.
//
// Behavior highlights:
//   - Gap and Warmup are successful final coordinates, not lookup failures.
//   - A non-nil empty or zero-value result returns ErrIndex.
//
// Inputs:
//   - r: a possibly nil VariationResult with caller-owned Points.
//
// Returns:
//   - Point: copy of the current last scheduled point, or Point{} on error.
//
// Errors:
//   - ErrNilResult: the receiver is nil.
//   - ErrIndex: the current Points slice has no entries.
//
// Determinism:
//   - Uses the final slice index without sorting, searching or recomputation.
//
// Complexity:
//   - Time O(1), Space O(1), no allocations on success.
//
// Notes:
//   - Concurrent mutation of Points is unsupported; independent read-only access is safe.
//   - Last reflects the caller-owned slice, not an immutable copy of the original grid.
//
// AI-Hints:
//   - Prefer Last after Compute; ComputeLast recalculates the entire input.
//   - Check Status before consuming numeric fields; do not backfill a final gap.
func (r *VariationResult) Last() (Point, error) {
	// Accessing len(r.Points) requires a non-nil receiver even for an empty slice.
	if r == nil {
		return Point{}, ErrNilResult
	}
	// At handles the index -1 for an empty result and copies the point by value.
	return r.At(len(r.Points) - 1)
}
