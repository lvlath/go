// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File types.go defines the classified-volume domain and public result carriers.
// These types keep storage, provenance, numerical validity and completeness distinct.

package cvd

// Side describes the supplied aggressor classification of a record.
// Its numeric encoding is not the arithmetic sign of the volume.
// Behavior highlights:
//   - Buy and Sell request opposite signed contributions; Unknown requests policy handling.
//
// Inputs:
//   - Trade.Side: one supported enum value, assigned by the upstream classifier.
//
// Errors:
//   - ErrSide: unsupported codes, or Unknown under RejectUnknown.
//
// Determinism:
//   - The supplied label alone selects the side branch; price is not consulted.
//
// Complexity:
//   - O(1) storage and dispatch.
//
// AI-Hints:
//   - Do not multiply Volume by the numeric value of Side, or interpret Unknown as Sell.
type Side uint8

const (
	// Unknown denotes an observation with no admitted aggressor classification.
	// TrackUnknown preserves the quantity separately; RejectUnknown rejects even zero.
	Unknown Side = iota

	// Buy denotes an aggressive purchase, contributing positive integer volume.
	// Its magnitude must not exceed MaxInt64, even if the current prefix is negative.
	Buy

	// Sell denotes an aggressive sale, contributing negative integer volume.
	// Its magnitude may reach 2^63 exactly, yielding MinInt64 without unary overflow.
	Sell
)

// Method identifies the upstream classification provenance of the entire batch.
// Compute preserves this label without classifying or verifying the source.
// Behavior highlights:
//   - Exchange flags, causal quote classification, tick rules and proxies remain distinct.
//
// Inputs:
//   - Options.Method or the method argument of a policy wrapper; must be nonzero and supported.
//
// Returns:
//   - Result.Method: the identical label on successful computation, including empty batches.
//
// Errors:
//   - ErrInvalidOption: missing or unsupported method, before shape and record checks.
//
// Determinism:
//   - Method is copied unchanged and never selects an alternative arithmetic kernel.
//
// Complexity:
//   - O(1) storage and validation.
//
// Notes:
//   - Keep classifier version, quantity units, availability cutoff and coverage in an upstream manifest.
//
// AI-Hints:
//   - Split different classification methods into separately labeled artifacts; never upgrade a proxy.
type Method uint8

const (
	// ExchangeAggressor denotes a venue-supplied aggressor flag after upstream normalization.
	// It is not evidence that the venue feed contained every execution or that its labels were verified.
	ExchangeAggressor Method = iota + 1

	// QuoteClassified denotes an upstream classifier using contemporaneously available quotes.
	// The caller owns the BBO alignment, stale-quote policy and ambiguity handling.
	QuoteClassified

	// TickRule denotes an upstream tick-direction classifier with a documented carry rule.
	// It is an inferred side, not an exchange-confirmed aggressor flag.
	TickRule

	// IntrabarProxy denotes an upstream signed interval-volume approximation.
	// One supplied interval is one record; completeness does not make it true trade-side flow.
	IntrabarProxy
)

// UnknownPolicy selects how unclassified records are handled.
// The zero value rejects all Unknown records, including zero volume.
// Behavior highlights:
//   - Tracking preserves uncertainty without changing the signed sum of known records.
//
// Inputs:
//   - Options.UnknownPolicy: RejectUnknown or TrackUnknown.
//
// Errors:
//   - ErrInvalidOption: unsupported policy; ErrSide: rejected Unknown record.
//
// Determinism:
//   - The policy is fixed for the entire batch and never inferred from the data.
//
// Complexity:
//   - O(1) storage and per-record dispatch.
//
// AI-Hints:
//   - Do not turn invalid Side codes into Unknown or discard unknown records to make strict mode pass.
type UnknownPolicy uint8

const (
	// RejectUnknown requires every supplied record to have a known side.
	// Any Unknown causes ErrSide and prevents publication, regardless of its volume.
	RejectUnknown UnknownPolicy = iota

	// TrackUnknown retains unclassified volume in an independent uint64 prefix.
	// Nonzero unknown volume makes Complete false until an explicit reset.
	TrackUnknown
)

// Trade carries one already classified observation in integer quantity units.
// The caller must normalize units and preserve chronological input order.
// Behavior highlights:
//   - Storage accepts the full uint64 quantity domain; signed delta admission is side-dependent.
//
// Inputs:
//   - Volume and Side are supplied together for one execution or explicitly labeled proxy interval.
//
// Errors:
//   - Compute returns ErrSide for rejected/unsupported sides and ErrOverflow for unrepresentable contributions.
//
// Determinism:
//   - One record maps to exactly one output index; duplicate timestamps are not coalesced.
//
// Complexity:
//   - O(1) storage per observation.
//
// Notes:
//   - Zero is an actual quantity, not a missing-value marker. No price or timestamp is inferred.
//
// AI-Hints:
//   - Never convert raw fractional quantities to integers by silently truncating them.
type Trade struct {
	// Volume is the nonnegative quantity in one caller-defined integer unit.
	Volume uint64
	// Side is the supplied classification, independent of the quantity magnitude.
	Side Side
}

// Options specifies classification provenance and unknown-record policy.
// Method is mandatory; the zero-value Options is invalid.
// Implementation:
//   - Stage 1: validate Method and then UnknownPolicy before input shape.
//   - Stage 2: pass the policy by value to the canonical kernel and retain Method in the result.
//
// Behavior highlights:
//   - The zero UnknownPolicy is strict, but there is no zero/default Method.
//
// Inputs:
//   - Method: explicit provenance; UnknownPolicy: explicit handling of unclassified records.
//
// Returns:
//   - Result.Method preserves Method, and the unknown policy determines admission and completeness.
//
// Errors:
//   - ErrInvalidOption: unsupported enum value, even on empty input.
//
// Determinism:
//   - The same options select the same admission rules throughout the batch.
//
// Complexity:
//   - O(1) storage and validation.
//
// Notes:
//   - Options contains value fields only; no callback, shared state or implicit classifier.
//
// AI-Hints:
//   - Never relabel a proxy as exchange-classified flow to satisfy a downstream filter.
type Options struct {
	// Method labels the upstream classification source for all supplied records.
	Method Method
	// UnknownPolicy determines whether Unknown is rejected or accounted for separately.
	UnknownPolicy UnknownPolicy
}

// Result contains one output per input record in input order.
// All slices have equal lengths and independent caller-owned storage after success.
// Implementation:
//   - Stage 1: allocate five channels with length equal to the admitted batch.
//   - Stage 2: write exact delta and prefixes, then their associated masks in index order.
//   - Stage 3: publish only after the final context check.
//
// Behavior highlights:
//   - Valid is true on success; Complete is equivalent to UnknownVolume == 0 per index.
//   - Reset clears the preceding segment before processing the current observation.
//
// Returns:
//   - Compute and its wrappers return non-nil empty channels for empty admitted input.
//   - Any error returns a nil *Result, never a partially populated artifact.
//
// Determinism:
//   - Channel index i corresponds exactly to input index i; Method is unchanged.
//
// Complexity:
//   - O(n) output storage (26*n payload bytes, excluding headers and allocator overhead).
//
// Notes:
//   - No input or output backing array is retained by the package; separate calls do not alias.
//   - Callers own mutations after return and must synchronize shared mutable results themselves.
//   - A manually constructed Result need not satisfy the invariants of a successful computation.
//
// Nilability:
//   - IsNil is safe on a nil receiver; the zero-value Result is not a computed empty result.
//
// AI-Hints:
//   - Complete does not prove market coverage or classifier accuracy.
//   - UnknownVolume is unsigned; do not cast it to int64 to estimate uncertainty bounds.
type Result struct {
	// Delta is the current record's signed contribution, zero for tracked Unknown.
	Delta []int64
	// Cumulative is the checked signed prefix within the current reset segment.
	Cumulative []int64
	// UnknownVolume is the checked unclassified quantity since reset, including this record.
	UnknownVolume []uint64
	// Valid identifies numerical determination of the classified prefix, always true on success.
	Valid []bool
	// Complete identifies absence of nonzero unknown quantity in this supplied segment prefix.
	Complete []bool
	// Method is the unchanged upstream classification label, not a certification of its accuracy.
	Method Method
}

// IsNil reports whether the result pointer is nil.
// A non-nil empty result is not a nil result, even when all channels have length zero.
// Implementation:
//   - Stage 1: compare the receiver to nil without dereferencing it.
//   - Stage 2: return the comparison unchanged.
//
// Behavior highlights:
//   - Implements the structural Nilable convention, including typed-nil interface values.
//
// Inputs:
//   - r: any *Result receiver, including nil.
//
// Returns:
//   - bool: true exactly when r == nil.
//
// Determinism:
//   - Pure pointer comparison; no package or result state is read.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// Notes:
//   - This predicate does not validate Result fields or replace checking an error.
//
// AI-Hints:
//   - Use IsNil for typed-nil values inside a non-nil interface; do not inspect slice length.
func (r *Result) IsNil() bool {
	return r == nil // Never dereference a potentially nil result.
}
