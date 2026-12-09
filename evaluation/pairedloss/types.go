// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines exact evaluation records and result artifacts.
// This file owns the public carriers, nilability and fixed numeric dimensions.
package pairedloss

const (
	wordBits         = 64 // Width of each uint64 limb.
	byteBits         = 8  // Wire byte width.
	fractionBits     = 52 // Explicit binary64 fraction; normals add one hidden bit.
	exponentBits     = 11 // Encoded binary64 order, including the reserved all-ones code.
	exponentMask     = (1 << exponentBits) - 1
	fractionMask     = (1 << fractionBits) - 1
	signMask         = uint64(1) << (wordBits - 1)
	hiddenBit        = uint64(1) << fractionBits
	unitShift        = 1074 // Exact dyadic unit is 2^-1074.
	sumBits          = 2163 // (2^64-1)*(2^53-1)*2^2046 is strictly below 2^2163.
	sumWords         = (sumBits + wordBits - 1) / wordBits
	sumBytes         = (sumBits + byteBits - 1) / byteBits
	contextStride    = 256 // Maximum row interval between context polls.
	floatBytes       = wordBits / byteBits
	traceBytesPerRow = floatBytes + 1 // One float64 and one bool payload.
)

// Row describes one already aligned observation and two forecasts.
// Each validity flag is independent; zero is a valid number when marked available.
//
// Implementation:
//   - Validate available components in field order, then intersect the masks.
//   - Accumulate absolute losses only on the intersection.
//
// Behavior highlights:
//   - Unavailable values are ignored even when non-finite.
//   - Each available value must be finite, even outside the intersection.
//
// Inputs: all numeric fields use the same target units and horizon.
// Returns: a value carrier with no referenced storage.
// Errors: Add and ScoreRows classify invalid available values as ErrValue.
// Determinism: actual, model, baseline validation order.
// Complexity: O(1) storage.
// Notes: the zero Row schedules one wholly unavailable observation.
// AI-Hints: set all three flags explicitly for a fully observed zero forecast.
type Row struct {
	// Actual is the matured target in the caller's declared units.
	Actual float64
	// Model is the candidate forecast for that exact target identity and horizon.
	Model float64
	// Baseline is the comparator forecast in the same units; a valid zero is legal.
	Baseline float64
	// ActualValid declares target availability at the evaluation cutoff.
	ActualValid bool
	// ModelValid declares availability of the candidate, independently of the target.
	ModelValid bool
	// BaselineValid declares availability of the comparator, independently of both others.
	BaselineValid bool
}

// Summary publishes counts, coverage and exact-pair loss metrics.
// The two definition flags distinguish unavailable quantities from defined zeros.
//
// Implementation:
//   - Count independent availability and the three-way intersection.
//   - Divide exact loss totals and exact signed difference only at publication.
//
// Behavior highlights:
//   - Coverage = PairedCount / ActualCount when ActualCount > 0.
//   - LossDefined holds iff PairedCount > 0; all undefined values are +0.
//
// Inputs: exact accumulated state, never previously rounded summaries.
// Returns: detached scalar values in original target units (coverage is unitless).
// Errors: failed publication returns Summary{} and ErrRange or ErrInput.
// Determinism: nearest-even rounding and canonical positive zeros.
// Complexity: O(1) storage; fixed-width publication work.
// Notes: a zero Summary does not certify successful computation; inspect error.
// AI-Hints: Gain is not BaseMAE minus ModelMAE evaluated in float64.
type Summary struct {
	// Scheduled counts every admitted row, including rows with no available component.
	Scheduled uint64
	// ActualCount counts available targets, the coverage denominator.
	ActualCount uint64
	// ModelCount counts available candidate forecasts, including those without a target.
	ModelCount uint64
	// BaselineCount counts available comparator forecasts independently.
	BaselineCount uint64
	// PairedCount counts the three-way intersection, the common loss denominator.
	PairedCount uint64
	// Coverage is nearest-even PairedCount/ActualCount, or +0 when undefined.
	Coverage float64
	// ModelMAE is the rounded mean of exact candidate absolute losses on pairs.
	ModelMAE float64
	// BaseMAE is the rounded mean of exact comparator absolute losses on pairs.
	BaseMAE float64
	// Gain is the independently rounded mean of exact baseline-minus-model losses.
	Gain float64
	// CoverageDefined is true exactly when ActualCount is nonzero.
	CoverageDefined bool
	// LossDefined is true exactly when PairedCount is nonzero.
	LossDefined bool
}

// Result combines the batch Summary with aligned row-level loss differences.
// RowDelta and Paired preserve every original index, including unavailable rows.
//
// Implementation:
//   - Allocate detached vectors once, then publish each paired row into private buffers.
//   - Publish the whole artifact only after successful scan and summary.
//
// Behavior highlights:
//   - An unpaired row has +0 and false, a defined zero delta may have true.
//   - Successful empty results contain non-nil empty vectors.
//
// Inputs: aligned rows with consistent units and horizon.
// Returns: caller-owned vectors and scalar summary; no retained alias.
// Errors: all batch failures return Result{} with nil slices.
// Determinism: original input order, exact signed difference rounded once.
// Complexity: O(n) output space.
// Notes: shallow copying Result aliases its slices; caller owns mutations.
// AI-Hints: preserve Paired when passing RowDelta to downstream resampling.
type Result struct {
	// Summary is the scalar report over the same intersection.
	Summary
	// RowDelta owns the original-index rounded signed differences; unpaired slots are +0.
	RowDelta []float64
	// Paired owns the aligned eligibility mask, including defined zero differences.
	Paired []bool
}

// IsNil reports pointer nilness without accessing any fields.
// It satisfies the ecosystem's structural nilable interface.
//
// Implementation:
//   - Compare the receiver pointer without dereferencing it.
//
// Behavior highlights:
//   - Implements core.Nilable structurally without a graph-package import.
//
// Returns: true iff the receiver is nil, including a typed nil in an interface.
// Errors: none.
// Determinism: pointer comparison only.
// Complexity: O(1) time and space.
// Notes: &Result{} is not nil; this is not an error or integrity check.
// AI-Hints: check the returned error before any data access, not IsNil alone.
func (r *Result) IsNil() bool { return r == nil }

var _ interface{ IsNil() bool } = (*Result)(nil)

// Accumulator stores bounded exact loss sums and availability counts.
// Its zero value is ready and copying the value makes an independent snapshot.
//
// Implementation:
//   - Validate rows and count capacity before committing exact losses.
//   - Merge disjoint folds by exact addition; publish on demand.
//   - Serialize the exact state rather than rounded metrics.
//
// Behavior highlights:
//   - Accepts wide intermediate losses even when individual deltas overflow.
//   - No row history, dynamic buffers, or retained references.
//
// Inputs: rows and compatible, non-overlapping fold states.
// Returns: Summary or independent PLL1 bytes via the corresponding methods.
// Errors: ErrInput, ErrValue, ErrRange, ErrState according to method boundary.
// Determinism: integer addition is associative and commutative within capacity.
// Complexity: O(W) storage and per-operation work, W=34 fixed words.
// Notes: single mutable owner; concurrent read/write or write/write unsupported.
// AI-Hints: never merge duplicate rows or average per-fold rounded metrics.
type Accumulator struct {
	// counts follows the exact PLL1 field order and obeys the admitted marginal laws.
	counts [countFields]uint64
	// model and base retain unrounded nonnegative sums in minimum-subnormal units.
	model, base wide
}

const (
	// The declaration order is the stable wire order; do not reorder these fields.
	countScheduled = iota
	countActual
	countModel
	countBaseline
	countPaired
	countFields
)
